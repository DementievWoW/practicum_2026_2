"""Recount review opportunities by unresolved triple, independently of automatic TP."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
LAB = HERE.parent
variant = sys.argv[1] if len(sys.argv) > 1 else 'luna-fix1'
if variant not in ('luna', 'luna-fix1'):
    raise SystemExit('Choose luna or luna-fix1')
sys.path.insert(0, str(HERE / variant))
from context import solve


def decode(link):
    k, label, value = link
    return k, tuple(label), tuple(value)


def observe(words):
    ordered = sorted(words, key=lambda w: (w[1][1], w[1][0], w[0]))
    chars = []
    for word, (x, y, r, b) in ordered:
        if chars:
            chars.append(None)
        breaks = [x + i * (r-x) // len(word) for i in range(len(word)+1)]
        chars.extend(None if char == ' ' else (a, y, z, b)
                     for char, a, z in zip(word, breaks, breaks[1:]))
    return '\n'.join(w[0] for w in ordered), chars


def summarize(rows, saved):
    seen = set()
    proposed = set()
    counts = Counter()
    by_id = {}
    for key, row in rows:
        text, boxes = observe(row['words'])
        digest = sha256(json.dumps([text, boxes], ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
        assert digest == row['input_sha256']
        seen.add(digest)
        outputs, trace = solve(text, boxes)
        assert [decode(p) for p in saved[key]] == outputs['full']
        assert len(trace) == len(outputs['review'])
        gold = Counter(map(decode, row['gold']))
        base = Counter(outputs['full'])
        misses = gold - base
        counts.update(annotations=1, tp=(gold & base).total(), fp=(base - gold).total(), fn=misses.total())
        links = outputs['review']
        assert len({a[1] for a, _ in links}) == len(links)
        for (a, b), (first, second, votes) in zip(links, trace):
            assert (a, b) == (first, second) and a[:2] == b[:2] and a != b
            assert not any(c[1] == a[1] for c in base)
            proposed.add((digest, a[1]))
            hits = [p for p in (a, b) if p in misses]
            assert len(hits) <= 1
            counts.update(lists=1, covered=len(hits), without_truth=int(not hits))
            state = 'tie' if bool(votes[0]) == bool(votes[1]) else ('short' if votes[0] else 'long')
            counts[state] += 1
            by_id.setdefault(key, []).append('short' if a in hits else 'long' if b in hits else 'neither')
    counts.update(observations=len(seen), unique_lists=len(proposed), unresolved=counts['fn']-counts['covered'])
    return dict(counts=dict(counts), hit_by_annotation=by_id)


def main():
    current = json.loads((HERE / 'luna/results.json').read_bytes())
    original = json.loads((LAB / 'ownership-cycle/luna/results.json').read_bytes())
    previous = json.loads((LAB / 'ownership-guard/luna/results.json').read_bytes())
    frozen = {f"{r['group']}/{r['key']}": r['outputs']['full'] for r in previous['rows']}
    old = [(f"{g}/{r['key']}", r) for g, items in original['pages'].items() for r in items]
    new = [(f"{r['input_sha256']}/{r['wrap']}", r) for r in current['rows']]
    assert len(old) == len(frozen) == len({k for k, _ in old}) == 229
    assert len(new) == len({k for k, _ in new}) == 192
    assert not {r['input_sha256'] for _, r in new} & {r['input_sha256'] for _, r in old}
    return {'paired': summarize(new, {k: r['outputs']['full'] for k, r in new}),
            'previous': summarize(old, frozen)}


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True, indent=2))
