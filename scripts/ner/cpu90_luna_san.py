"""Prepare Sanorian synthetic PII spans from pinned JSON files."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import urllib.request

REV = '4a12c9325692ebb16c7b6556552f344194caf59a'
MAP = {'person': 'PERSON', 'passport': 'PASSPORT', 'inn': 'INN',
       'phone': 'ТЕЛЕФОН', 'url': 'URL', 'email': 'EMAIL',
       'snils': 'СНИЛС', 'organization': 'ОРГАНИЗАЦИЯ'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, required=True)
    directory = parser.parse_args().dir
    directory.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = collections.Counter()
    labels = collections.Counter()
    hashes = {}
    rows = []
    checksums = {
        'synth_domain.json': '13059a3c04fd2a5e2a77872b49da7614864a111e865afe290c7674e3ccee57de',
        'synth_weak_v2.json': '6eaa4a0d36ae9b1a2fed855e66a86ef3b92a7d1fdd319c50af9540cef22e9d8a',
    }
    for name, sha in checksums.items():
        if not (directory / name).exists():
            url = f'https://huggingface.co/datasets/Sanorian/ru-pii-synthetic/resolve/{REV}/{name}'
            urllib.request.urlretrieve(url, directory / name)
        raw = (directory / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if hashes[name] != sha:
            raise ValueError(f'Checksum mismatch for {name}')
        for i, row in enumerate(json.loads(raw)):
            tokens = row['tokenized_text']
            # Original whitespace is unavailable. Reconstruct deterministically.
            offsets = []
            text = ''
            for token in tokens:
                if text:
                    text += ' '
                offsets.append(len(text))
                text += token
            entities = []
            for start, end, label in row['ner']:
                if not 0 <= start <= end < len(tokens):
                    raise ValueError((name, i, start, end))
                if label in MAP:
                    a, b = offsets[start], offsets[end] + len(tokens[end])
                    if not 0 <= a < b <= len(text):
                        raise ValueError("Invalid reconstructed interval")
                    entities.append({'start': a, 'end': b, 'type': MAP[label]})
                else:
                    counts['excluded_label:' + label] += 1
            if not 1 <= len(text) <= 25000 or text in seen:
                counts['filtered'] += 1
                continue
            seen.add(text)
            labels.update(e['type'] for e in entities)
            rows.append({'id': f'{name}:{i}', 'text': text, 'lang': 'ru', 'entities': entities})
    out = directory / 'eval.jsonl'
    with out.open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {'source': 'https://huggingface.co/datasets/Sanorian/ru-pii-synthetic',
               'revision': REV, 'license': 'MIT (dataset card)',
               'text_reconstructed': 'Tokens joined with single spaces; original whitespace unavailable.',
               'span_convention': 'source token indices inclusive; output character offsets half-open',
               'mapping': MAP, 'excluded_and_filtered': counts, 'rows': len(rows),
               'entities': labels, 'sha256_inputs': hashes,
               'sha256_eval': hashlib.sha256(out.read_bytes()).hexdigest()}
    print(json.dumps(summary, ensure_ascii=False))
if __name__ == '__main__':
    main()
