"""Check the first field only. Keep the frozen full output distinct from additions."""
from collections import Counter
import json
from review_coverage import solve, observe, HERE

examples = json.loads((HERE / 'sol/results.json').read_bytes())['fresh']
sample = next(v for v in examples if v['name'] == 'fresh-long-repeat')
core = sample['words'][:5]
label = tuple(core[0][1])
long_link = ('ГОРОД', label, (339, 91, 397, 150))
short_link = ('ГОРОД', label, (341, 91, 397, 111))
results = []
for votes in (0, 1, 2):
    words = core + [(word, (x, y+120*i, r, b+120*i)) for i in range(votes)
                    for word, (x, y, r, b) in sample['words'][5:]]
    for x in (81, 92, 341, 700):
        for y in (111, 112, 130):
            out, _ = solve(*observe(words + [('City', (x, y, x+32, y+20))]))
            independent = x == 700
            options = [p for p in out['review'] if p[0][1] == label]
            assert options == ([(short_link, long_link)] if independent else [])
            for method, needed in [('one', 1), ('two', 2)]:
                assert out[method][:len(out['full'])] == out['full']
                extra = Counter(out[method]) - Counter(out['full'])
                expected = Counter([long_link]) if independent and votes >= needed else Counter()
                assert extra == expected, (method, votes, x, y, extra)
            results.append([votes, x, y, len(options), int(short_link in out['full'])])
assert len(results) == 36
print(json.dumps(dict(columns=['votes', 'x', 'y', 'lists', 'inherited_short'], rows=results)))
