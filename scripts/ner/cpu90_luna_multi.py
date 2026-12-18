"""Export pinned public PII test corpora. Requires pyarrow for Gretel parquet."""
import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request

SOURCES = {
    'ru': ('redmadrobot-rnd/pii_benchmark', 'f77ea831274daf980cc45c61a93c226be9d978d6', 'test.csv', '6bf544a380a3ee5bec94b946124bea3afaecce49e734679ad0f0c0e7c12977bb'),
    'en': ('gretelai/synthetic_pii_finance_multilingual', '7b844d16738527a04264f50214cb426a4cea0897', 'data/English_test-00000-of-00001.parquet', 'c02b06d3c5b7c375525136d6f74acc52ab8fc07fa863d0aa50734910ec0ef2ad'),
}
RU = dict(FIRST_NAME='ИМЯ', LAST_NAME='ФАМИЛИЯ', MIDDLE_NAME='ОТЧЕСТВО', STREET='УЛИЦА', HOUSE='ДОМ_КВАРТИРА', CITY='ГОРОД', COUNTRY='СТРАНА', REGION='МЕСТОПОЛОЖЕНИЕ', EMAIL='EMAIL', PHONE='ТЕЛЕФОН', IP_ADDRESS='IP', SNILS='СНИЛС', CREDIT_CARD='КАРТА_PAN', URL='URL')
EN = dict(first_name='ИМЯ', last_name='ФАМИЛИЯ', email='EMAIL', phone_number='ТЕЛЕФОН', date_of_birth='ДАТА_РОЖДЕНИЯ', swift_bic_code='SWIFT', credit_card_number='КАРТА_PAN', credit_card_security_code='КАРТА_CVV', iban='IBAN', ipv4='IP', ipv6='IP', api_key='ТОКЕН', password='ПАРОЛЬ', user_name='ЛОГИН')

def load(lang, directory):
    repo, rev, file, digest = SOURCES[lang]
    path = directory / (lang + ('.csv' if lang == 'ru' else '.parquet'))
    if not path.exists():
        url = f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}'
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('download checksum mismatch')
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('cached checksum mismatch')
    if lang == 'ru':
        return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    import pyarrow.parquet as pq
    return pq.read_table(io.BytesIO(data)).to_pylist()

def ru_spans(row):
    text = row['text']
    tokens, tags = json.loads(row['tokens']), json.loads(row['ner_tags'])
    if len(tokens) != len(tags):
        raise ValueError('token/tag mismatch')
    pos = 0
    spans = []
    active = None
    for token, tag in zip(tokens, tags):
        start = text.find(token, pos)
        if start < 0 or text[pos:start].strip():
            raise ValueError('token alignment')
        end = start + len(token)
        pos = end
        if tag == 'O':
            active = None
            continue
        prefix, label = tag.split('-', 1)
        if prefix == 'I' and active is not None and active[0] == label:
            active[1]['end'] = end
        elif prefix in ('B', 'I'):
            item = dict(start=start, end=end, type=RU.get(label))
            active = (label, item)
            spans.append(item)
        else:
            raise ValueError('unexpected tag')
    if text[pos:].strip():
        raise ValueError('unmatched suffix')
    return [s for s in spans if s['type']]

def en_spans(row):
    text = row['generated_text']
    return [dict(start=s['start'], end=s['end'], type=EN[s['label']])
            for s in json.loads(row['pii_spans']) if s['label'] in EN]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=Path, required=True)
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    seen = set()
    with (args.dir / 'eval.jsonl').open('x', encoding='utf8') as out:
        for lang in SOURCES:
            counts = collections.Counter()
            types = collections.Counter()
            for index, row in enumerate(load(lang, args.dir)):
                text = row['text' if lang == 'ru' else 'generated_text']
                if len(text) > 25000 or not text.strip():
                    counts['length'] += 1
                    continue
                key = hashlib.sha256(text.encode()).digest()
                if key in seen:
                    counts['duplicate'] += 1
                    continue
                try:
                    spans = ru_spans(row) if lang == 'ru' else en_spans(row)
                    spans.sort(key=lambda s: (s['start'], s['end']))
                    if any(not 0 <= s['start'] < s['end'] <= len(text) for s in spans):
                        raise ValueError('invalid bounds')
                except (ValueError, KeyError, TypeError):
                    counts['invalid'] += 1
                    continue
                seen.add(key)
                counts['written'] += 1
                types.update(s['type'] for s in spans)
                out.write(json.dumps(dict(id=f'luna-{lang}-{index}', text=text, lang=lang, entities=spans), ensure_ascii=False) + '\n')
            stats[lang] = dict(counts=counts, types=types)
    stats['sha256'] = hashlib.sha256((args.dir / 'eval.jsonl').read_bytes()).hexdigest()
    print(json.dumps(stats, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
