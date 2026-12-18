"""Prepare marked synthetic OOF disputes locally before requesting a billed GPU."""

import argparse
import json
from collections import Counter

import torch

import c200_train
import objection_features as expert
import pii_rules
import rush_engine
import v6_restore

OUT = c200_train.OUT.parent / 'colab-arbiter'


def examples(text, engine):
    raw = list(pii_rules.scan(text))
    fixed = v6_restore.rules3(text, raw)
    e8, sparse = set(engine._e8(text)), set(engine._sparse(text))
    alt = expert.proposals(text)
    pool = sorted(e8 | sparse | fixed | alt)
    for a, b, k in pool:
        candidate = a, b, k
        if not 0 <= a < b <= len(text):
            continue
        conflicts = sum(x < b and a < y and span != candidate for span in pool for x, y, _ in [span])
        if not conflicts and (candidate in fixed or candidate not in alt):
            continue
        evidence = expert.evidence(text, a, b, k, True)
        evidence.update(rule=float(candidate in fixed), e8=float(candidate in e8),
                        sparse=float(candidate in sparse), alternative=float(candidate in alt),
                        conflicts=float(min(conflicts, 8)))
        yield candidate, {'text': expert.window(text, a, b, True), 'type': k, 'evidence': evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(1)
    root = c200_train.OUT
    train = root / 'train.jsonl'
    manifest = json.loads((root / 'manifest.json').read_text())
    sha = c200_train.file_hash(train)
    if sha != manifest['train_sha'] or manifest['documents'] != 210200:
        raise ValueError('Unexpected synthetic training corpus')
    experts = []
    hashes = {}
    for fold in (0, 1):
        path = root / f'oof{fold}.pt'
        ck = torch.load(path, weights_only=True, map_location='cpu')
        if ck['fold'] != fold or ck['sha'] != sha:
            raise ValueError('Wrong out-of-fold predictor')
        experts.append(c200_train.load_sparse(path))
        hashes[str(fold)] = c200_train.file_hash(path)
    OUT.mkdir(exist_ok=True)
    dest = OUT / 'fit.jsonl'
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix('.partial')
    engine = rush_engine.Engine()
    counts = Counter()
    with train.open() as stream, tmp.open('w') as f, torch.inference_mode():
        for line in stream:
            row = json.loads(line)
            engine._sparse = experts[row['fold']]
            gold = {(e['start'], e['end'], e['type']) for e in row['entities']}
            seen = False
            for span, record in examples(row['text'], engine):
                record['y'] = int(span in gold)
                f.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                counts['positive' if record['y'] else 'negative'] += 1
                seen = True
            counts['routed'] += seen
            counts['documents'] += 1
            if counts['documents'] % 25000 == 0:
                print(dict(counts), flush=True)
    if counts['documents'] != manifest['documents'] or not counts['positive'] or not counts['negative']:
        raise ValueError(counts)
    tmp.replace(dest)
    report = {'train_sha256':sha, 'oof':hashes, 'e8':rush_engine.E8_HASH,
              'fit_sha256': c200_train.file_hash(dest), 'counts':counts}
    (OUT/'manifest.json').write_text(json.dumps(report,indent=2))
    print(dict(counts))


if __name__ == '__main__':
    main()
