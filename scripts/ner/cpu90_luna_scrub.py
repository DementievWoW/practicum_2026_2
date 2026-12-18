"""Convert pinned pii-scrub synthetic records into a conservative external gold set."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import urllib.request
import re
import unicodedata

REV = 'e371ec75cccc8a167e3b57c63644b69c2eafa631'
SOURCE = f'https://raw.githubusercontent.com/daniil4545/pii-scrub/{REV}/tests/data/synthetic.jsonl'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def align(text, parts):
    """Return unique ordered nonoverlapping placement, including repeated fragments."""
    if not isinstance(parts, list) or not parts or any(not isinstance(p, str) or not p for p in parts):
        raise ValueError('invalid_parts')
    solutions = []

    def visit(i, end, spans):
        if len(solutions) >= 2:
            return
        if i == len(parts):
            solutions.append(spans)
            return
        p = parts[i]
        start = text.find(p, end)
        while start >= 0 and len(solutions) < 2:
            visit(i+1, start+len(p), spans+[(start, start+len(p))])
            start = text.find(p, start+1)

    visit(0, 0, [])
    if len(solutions) != 1:
        raise ValueError('ambiguous_or_missing_parts')
    return solutions[0]


def classify(text, secret, spans):
    kind, form = secret['kind'], secret['form']
    a, b = spans[0][0], spans[-1][1]
    value = text[a:b]
    # Permit only literal formatting between fragments. Spoken encodings and relays
    # cannot be represented faithfully as one schema entity.
    if any(not re.fullmatch(r'[ .()+-]*', text[x[1]:y[0]]) for x, y in zip(spans, spans[1:])):
        raise ValueError('nonliteral_fragments')
    if kind == 'birthdate' and form == 'text' and re.fullmatch(r'\d{2}[./-]\d{2}[./-]\d{4}', value):
        label = 'ДАТА_РОЖДЕНИЯ'
    elif kind == 'org' and form in ('bare', 'quoted') and len(spans) == 1:
        label = 'ОРГАНИЗАЦИЯ'
    elif kind == 'email' and form == 'ascii' and re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', value):
        label = 'EMAIL'
    elif kind == 'phone' and form == 'digits' and re.fullmatch(r'[+\d ()-]+', value) and 10 <= len(re.sub(r'\D', '', value)) <= 15:
        label = 'ТЕЛЕФОН'
    elif kind == 'inn' and form == 'digits' and value.isdigit() and len(value) in (10, 12):
        label = 'ИНН_ЮЛ' if len(value) == 10 else 'ИНН_ФЛ'
    elif kind == 'snils' and form == 'digits' and re.fullmatch(r'\d{3}[- ]\d{3}[- ]\d{3}[- ]\d{2}', value):
        label = 'СНИЛС'
    elif kind == 'card' and form == 'digits' and re.fullmatch(r'[\d -]+', value) and 13 <= len(re.sub(r'\D', '', value)) <= 19:
        label = 'КАРТА_PAN'
    else:
        raise ValueError('unsupported:' + kind + ':' + form)
    return {'start': a, 'end': b, 'type': label}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, required=True)
    directory = parser.parse_args().dir
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / 'synthetic.jsonl'
    if not source.exists():
        urllib.request.urlretrieve(SOURCE, source)
    if digest(source) != '010a7d7e24f39088dee6aecaf2e0ea1feab5a2854be68eef06b353e7da7894c9':
        raise ValueError('Source does not match pinned revision')
    counts, labels, reasons = Counter(), Counter(), Counter()
    seen, rows = set(), []
    for line in source.read_text(encoding='utf-8').splitlines():
        counts['source_documents'] += 1
        r = json.loads(line)
        t = r['text']
        if not isinstance(t, str) or not t.strip() or len(t) > 25000:
            reasons['text_contract'] += 1
            continue
        entities = []
        errors = set()
        for s in r['secrets']:
            try:
                spans = align(t, s['parts'])
                entities.append(classify(t, s, spans))
            except ValueError as exc:
                errors.add(str(exc))
        if errors:
            counts['excluded_incomplete_gold'] += 1
            reasons.update(errors)
            continue
        entities.sort(key=lambda e: (e['start'], e['end']))
        if any(a['end'] > b['start'] for a, b in zip(entities, entities[1:])):
            reasons['overlap'] += 1
            continue
        key = normalize(t)
        if key in seen:
            counts['normalized_duplicates'] += 1
            continue
        seen.add(key)
        labels.update(e['type'] for e in entities)
        counts['retained_documents'] += 1
        counts['retained_empty'] += not entities
        rows.append({'id': r['id'], 'text': t, 'lang': 'ru', 'entities': entities})
    out = directory / 'eval.jsonl'
    with out.open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    metadata = {'source': SOURCE, 'revision': REV, 'sha256_source': digest(source),
                'sha256_eval': digest(out), 'counts': counts, 'labels': labels,
                'exclusion_reasons_document_level': reasons,
                'policy': 'Unique ordered literal spans; no text edits. Exclude whole documents with unsupported, ambiguous or nonliteral annotations. Names, places, addresses, passports and accounts lack unambiguous schema subtypes. Deduplicate NFKC + casefold + whitespace.'}
    (directory / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == '__main__':
    main()
