"""Export pinned public validation parquet; requires pyarrow. No remote code."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import urllib.request
import unicodedata
import pyarrow.parquet as pq

REV = '55acbec07fb04a18455111a34337cb515a7f821e'
SHA = 'f0214bc318d4bd38808671f4a95a95acabea118cc846334dd29a8f753a9d8cd2'
MAP = dict(FULL_NAME='PERSON', PASSPORT='PASSPORT', INN='INN',
           DATE_OF_BIRTH='ДАТА_РОЖДЕНИЯ', BIRTH_PLACE='МЕСТО_РОЖДЕНИЯ',
           COUNTRY='СТРАНА', PASSPORT_ISSUER='ПАСПОРТ_КЕМ_ВЫДАН',
           DEPARTMENT_CODE='ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ', CITY='ГОРОД',
           STREET='УЛИЦА', POSTCODE='ИНДЕКС', EMAIL='EMAIL', PHONE='ТЕЛЕФОН',
           CARD_NUMBER='КАРТА_PAN', CVV='КАРТА_CVV', PIN='КАРТА_PIN')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, required=True)
    directory = parser.parse_args().dir
    directory.mkdir(parents=True, exist_ok=True)
    src = directory / 'source.parquet'
    if not src.exists():
        url = f'https://huggingface.co/datasets/Powpowpow23/ru-pii-ner-data/resolve/{REV}/data/validation.parquet'
        urllib.request.urlretrieve(url, src)
    if hashlib.sha256(src.read_bytes()).hexdigest() != SHA:
        raise ValueError("Validation parquet checksum mismatch")
    rows = pq.read_table(src).to_pylist()
    counts = collections.Counter()
    seen = set()
    output = directory / 'eval.jsonl'
    with output.open('x', encoding='utf8') as out:
        for r in rows:
            text = r['text']
            if len(text) > 25000:
                counts['too_long'] += 1
                continue
            key = ''.join(unicodedata.normalize('NFKC', text).casefold().replace('ё','е').split())
            if key in seen:
                counts['duplicate'] += 1
                continue
            seen.add(key)
            for i, e in enumerate(r['entities']):
                for f in r['entities'][:i]:
                    if max(e['start'], f['start']) < min(e['end'], f['end']):
                        counts['source_overlap_pairs'] += 1
                        if (e['start'] <= f['start'] and e['end'] >= f['end']) or (f['start'] <= e['start'] and f['end'] >= e['end']):
                            counts['source_nested_pairs'] += 1
            entities = []
            for e in r['entities']:
                a,b,t = e['start'],e['end'],e['type']
                if not 0 <= a < b <= len(text):
                    raise ValueError("Invalid source interval")
                counts['source_'+t] += 1
                if t in MAP:
                    entities.append(dict(type=MAP[t],start=a,end=b))
            for i,e in enumerate(entities):
                for f in entities[:i]:
                    if max(e['start'],f['start']) < min(e['end'],f['end']):
                        counts['overlap_pairs'] += 1
                        if (e['start'] <= f['start'] and e['end'] >= f['end']) or (f['start'] <= e['start'] and f['end'] >= e['end']):
                            counts['nested_pairs'] += 1
            counts['rows'] += 1
            counts['entities'] += len(entities)
            counts['empty_mapped'] += not entities
            out.write(json.dumps(dict(id=r['id'],text=text,lang='ru',entities=entities),ensure_ascii=False)+'\n')
    report = dict(revision=REV, source_sha256=SHA, output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                  mapping=MAP, counts=dict(counts),
                  limitations=['Synthetic, development-exposed; not independent of A1.',
                  'Author reports partial supervision; excluded labels and unsupervised types must not be scored as negatives.',
                  'Full name, passport and INN retained as generic types. HOUSE, APARTMENT, CITIZENSHIP and other unmapped labels excluded.',
                  'Phone and email replaced by author; phone formats unrepresentative.'])
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
