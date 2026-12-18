"""Validate authored synthetic data and prepare prediction-free Sol packets."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict

import scraber80 as s
from dual_label import decode

ROOT = s.OUT.parent / 'roadmap'
PILOT = ROOT / 'pilot-v2'
ARMS = ('general', 'targeted')


def rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def write(path, records):
    body = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in records)
    if path.exists():
        if path.read_text(encoding='utf-8') != body:
            raise ValueError(f'Frozen artifact differs: {path}')
    else:
        path.write_text(body, encoding='utf-8')
    return hashlib.sha256(body.encode()).hexdigest()


def inventory():
    values = json.loads(s.LABELS.read_text())
    return [values[str(i)] for i in range(1, 71)]


def validate(row, allowed):
    if not isinstance(row['id'], str) or not isinstance(row['family_id'], str) or not row['text'].strip():
        raise ValueError('Missing ID, family or text')
    end = 0
    for e in sorted(row['entities'], key=lambda e: (e['start'], e['end'])):
        a, b = e['start'], e['end']
        if (type(a) is not int or type(b) is not int or not end <= a < b <= len(row['text'])
                or e['type'] not in allowed or row['text'][a:b].strip() != row['text'][a:b]):
            raise ValueError(f'Invalid span in {row["id"]}')
        end = b


def prepare(per_family, arms, packet_size):
    allowed = set(inventory())
    controls = [ROOT / 'controls' / f'{split}.jsonl' for split in ('calibration', 'dev', 'final')]
    seen = {s.text_hash(r['text']) for path in (s.STRICT, *controls) for r in rows(path)}
    ids = set()
    PILOT.mkdir(exist_ok=True)
    blind = PILOT / 'review-input'
    blind.mkdir(exist_ok=True)
    (PILOT / 'review-output').mkdir(exist_ok=True)
    packet_ids = {}
    stats = {}
    rng = random.Random(901)
    for arm in (a for a in ARMS if a not in arms):
        for letter in 'ab':
            path = ROOT / f'{arm}-{letter}.jsonl'
            if path.exists():
                seen.update(s.text_hash(r['text']) for r in rows(path))
    for arm in arms:
        families = defaultdict(list)
        authors = []
        duplicates = 0
        for letter in 'ab':
            path = ROOT / f'{arm}-{letter}.jsonl'
            for row in rows(path):
                validate(row, allowed)
                if arm == 'general' and letter == 'a':
                    row['family_id'] = row['family_id'].rsplit('-', 1)[0]
                text = s.text_hash(row['text'])
                if row['id'] in ids:
                    raise ValueError(f'Duplicate {row["id"]}')
                ids.add(row['id'])
                if text in seen:
                    duplicates += 1
                    continue
                seen.add(text)
                families[row['family_id']].append(row)
                authors.append(row)
        if len(authors) + duplicates != 5000:
            raise ValueError(f'{arm}: expected 5000 input rows, got {len(authors) + duplicates}')
        sample = []
        for key in sorted(families):
            group = families[key][:]
            rng.shuffle(group)
            # Sweep both annotated and empty cases where the family contains both.
            order = []
            for positive in (True, False):
                match = next((r for r in group if bool(r['entities']) == positive), None)
                if match is not None:
                    order.append(match)
            sample.extend((order + [r for r in group if r not in order])[:per_family])
        stats[arm] = {'authored': len(authors), 'duplicates_excluded': duplicates, 'families': len(families), 'sampled': len(sample),
                      'authored_sha': write(PILOT/f'{arm}-authored.jsonl', authors)}
        for start in range(0, len(sample), packet_size):
            name = f'{arm}-{start // packet_size:02}'
            group = sample[start:start+packet_size]
            hashed = write(blind/f'{name}.jsonl', [[r['id'],r['text']] for r in group])
            packet_ids[name] = {'ids': [r['id'] for r in group], 'sha256': hashed}
    for arm in arms:
        write(PILOT/f'{arm}-manifest.jsonl', [{'stats': stats[arm], 'packets': {
            k: v for k, v in packet_ids.items() if k.startswith(arm+'-')}}])
    print(stats, len(packet_ids))


def merge():
    labels = inventory()
    answers = {}
    packets = {name: packet for arm in ARMS for manifest in rows(PILOT/f'{arm}-manifest.jsonl')
               for name, packet in manifest['packets'].items()}
    for name, packet in packets.items():
        source = PILOT/'review-input'/f'{name}.jsonl'
        if s.file_hash(source) != packet['sha256']:
            raise ValueError('Changed packet')
        response = rows(PILOT/'review-output'/f'{name}.jsonl')
        if len(response) != len(packet['ids']) or {r[0] for r in response} != set(packet['ids']):
            raise ValueError(f'Incomplete or duplicate response: {name}')
        for r in response:
            if len(r) not in (2, 3) or r[0] in answers:
                raise ValueError('Invalid reviewer row')
            answers[r[0]] = r[1:]
    stats = {}
    for arm in ARMS:
        accepted, disputed = [], []
        counts = Counter()
        for row in rows(PILOT/f'{arm}-authored.jsonl'):
            if row['id'] not in answers:
                counts['unchecked'] += 1
                continue
            data = answers[row['id']]
            entities = decode(row['text'], data[0], labels)
            gold = sorted((e['start'],e['end'],e['type']) for e in row['entities'])
            other = sorted((e['start'],e['end'],e['type']) for e in entities)
            if gold != other or (len(data) == 2 and data[1]):
                counts['disputed'] += 1
                disputed.append({**row, 'sol': entities, 'note': data[1] if len(data)==2 else ''})
            else:
                counts['accepted'] += 1
                accepted.append(row)
        stats[arm] = {**counts, 'accepted_sha': write(PILOT/f'{arm}.jsonl', accepted)}
        write(PILOT/f'{arm}-disputed.jsonl', disputed)
    write(PILOT/'verification.jsonl', [stats])
    forbidden = {
        s.text_hash(r['text'])
        for path in [*(ROOT/'controls'/f'{split}.jsonl' for split in ('calibration', 'dev', 'final')),
                     *(PILOT/f'{arm}.jsonl' for arm in ARMS)]
        for r in rows(path)
    }
    cycle_train = s.ROOT/'experiments/ner/cycle/data/train.jsonl'
    audit = {'pilot_sha256': {arm: stats[arm]['accepted_sha'] for arm in ARMS},
             'excluded_train_ids': [r['id'] for r in rows(cycle_train) if s.text_hash(r['text']) in forbidden]}
    dest = PILOT/'audit.json'
    body = json.dumps(audit, ensure_ascii=False, sort_keys=True) + '\n'
    if dest.exists() and dest.read_text(encoding='utf-8') != body:
        raise ValueError('Frozen training audit differs')
    dest.write_text(body, encoding='utf-8')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'merge'])
    parser.add_argument('--per-family', type=int, default=14)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--packet-size', type=int, default=56)
    args = parser.parse_args()
    if args.stage == 'prepare':
        if args.per_family < 1 or args.packet_size < 1:
            parser.error('sample and packet sizes must be positive')
        prepare(args.per_family, (args.arm,) if args.arm else ARMS, args.packet_size)
    else:
        merge()
