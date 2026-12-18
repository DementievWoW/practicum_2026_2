"""Export independently agreed synthetic cases for frozen --extra scoring."""

import json

from ner.colab_disputes_train import BASE
from ner.dual_label import decode, extended_schema


def main():
    labels = list(extended_schema())
    accepted, held = [], []
    seen = set()
    for batch in ('a', 'b'):
        authors = list(map(json.loads, (BASE / f'luna-{batch}.jsonl').read_text().splitlines()))
        reviews = list(map(json.loads, (BASE / f'sol-{batch}.jsonl').read_text().splitlines()))
        checked = {r[0]:r[1:] for r in reviews}
        if len(checked) != len(authors) or len(checked) != len(reviews):
            raise ValueError('Missing reviewers or duplicate rows')
        for r in authors:
            doc = r['id']
            review = checked.pop(doc)
            if doc in seen:
                raise ValueError(doc)
            seen.add(doc)
            expected = {(e['start'],e['end'],e['type']) for e in r['entities']}
            actual = {(e['start'],e['end'],e['type']) for e in decode(r['text'],review[0],labels)}
            if expected == actual and not any(review[1:]):
                accepted.append({**r, 'family_id': f'luna-{batch}-{(int(doc[1:])-1)//2}'})
            else:
                held.append({'id':doc, 'note':bool(any(review[1:])), 'disagreement':expected!=actual})
    for name, records in [('fresh-agreed',accepted), ('fresh-held',held)]:
        with (BASE / f'{name}.jsonl').open('x') as out:
            for record in records:
                out.write(json.dumps(record,ensure_ascii=False)+'\n')
    print('accepted',len(accepted),'held',len(held))


if __name__ == '__main__':
    main()
