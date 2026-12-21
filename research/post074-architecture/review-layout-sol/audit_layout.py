"""Independent local audit of the saved synthetic coordinate experiment."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

REVIEW = Path(__file__).resolve().parent
LAB = REVIEW.parent
ROOT = LAB.parents[1]
sys.path.insert(0, str(LAB))
import layout_families as subject
from forms import Page

FAMILIES = ('stacked', 'inline', 'mixed')
SCENARIOS = ('clean', 'shift', 'stagger', 'empty', 'refusal', 'same', 'wrap', 'decoy', 'orphan')
ANGLES = (0, 90, 180, 270)
METHODS = {'46a': subject.columns.parts, 'local': subject.local, 'joined': subject.joined}

# Fixed independent fixture contract, not derived from the generator's gold.
RU = [('ГОРОД', 'Город', 'Лумир'), ('БАНК', 'Банк', 'Зетфонд'),
      ('ДОЛЖНОСТЬ', 'Должность', 'Снежник'), ('СТРАНА', 'Гражданство', 'Мелия')]
EN = [('СТРАНА', 'Citizenship', 'Ardovia'), ('ДОЛЖНОСТЬ', 'Occupation', 'Mistseer'),
      ('ГОРОД', 'City', 'Orbella'), ('БАНК', 'Bank', 'Faycredit')]


def box(word, x, y):
    return (x, y, x + 8 * len(word), y + 20)


def expected_fixture(family, scenario):
    items, expected, empty = [], [], []
    for i in range(6):
        column, row = divmod(i, 3)
        roles = RU if scenario in ('clean', 'empty', 'same', 'decoy') else EN
        kind, label, value = roles[i % 4]
        x, y = 40 + 580 * column, 50 + 260 * row + 12 * column
        label_box = box(label, x, y)
        items.append((label, label_box))
        horizontal = family == 'inline' or family == 'mixed' and row == 1
        value_x = x + 260 * horizontal
        value_y = y + 55 * (not horizontal)
        if scenario == 'shift':
            value_x += 30 if horizontal else 55
        if scenario == 'stagger':
            value_y += 12 if horizontal else 35
        if scenario in ('empty', 'refusal') and i % 2 == 0:
            empty.append(label_box)
            if scenario == 'refusal':
                items.append(('none', box('none', value_x, value_y)))
            continue
        if scenario == 'same':
            value = 'Лумир'
        value_box = box(value, value_x, value_y)
        items.append((value, value_box))
        if scenario == 'decoy':
            items.append(('Макет', box('Макет', value_x + 150, value_y)))
        pieces = [value_box]
        if scenario in ('wrap', 'orphan'):
            tail = box('Vela', value_x, value_y + 30)
            items.append(('Vela', tail))
            if scenario == 'wrap':
                pieces.append(tail)
        envelope = (min(p[0] for p in pieces), min(p[1] for p in pieces),
                    max(p[2] for p in pieces), max(p[3] for p in pieces))
        expected.append((str(i), kind, label_box, envelope, pieces))
    return Counter(items), expected, empty


def observation_key(txt, boxes):
    return (txt, tuple(boxes))


def pixel_turn(rect, angle, width, height):
    if rect is None:
        return None
    # Pixel centres rotated counterclockwise in a top-down raster.
    left, top, right, bottom = rect
    pixels = [(x, y) for x in (left, right - 1) for y in (top, bottom - 1)]
    for _ in range(angle // 90):
        pixels = [(y, width - 1 - x) for x, y in pixels]
        width, height = height, width
    return (min(x for x, y in pixels), min(y for x, y in pixels),
            max(x for x, y in pixels) + 1, max(y for x, y in pixels) + 1)


def measure(truth, proposed, baseline, empty):
    p = Counter(proposed)
    t = Counter(truth)
    base_fp = Counter(baseline) - t
    fp = p - t
    return {'tp': sum((p & t).values()), 'fp': sum(fp.values()), 'fn': sum((t - p).values()),
            'new_fp': sum((fp - base_fp).values()),
            'removed_fp': sum((base_fp - fp).values()),
            'empty_fp': sum(n for (_, l, _), n in fp.items() if l in empty)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fresh_probe(name, items, truth_indices, empty_indices):
    words = [(s, box(s, x, y)) for s, x, y in items]
    references = [(kind, words[l][1], words[v][1]) for kind, l, v in truth_indices]
    empty = [words[i][1] for i in empty_indices]
    p = Page(name, 'independent', (1200, 900), words, [], empty, [])
    outputs = {key: run(*p.observation()) for key, run in METHODS.items()}
    return {'name': name, 'words': words, 'truth': references, 'empty': empty,
            'predictions': outputs,
            'stats': {key: measure(references, out, outputs['46a'], empty)
                      for key, out in outputs.items()}}


def audit():
    expected_readme = 'c91fab38f037bba1691bee9ba628ffdc415e8b086880c37077b28ce056859027'
    assert digest(LAB / 'README.md') == expected_readme
    manifest = LAB / 'manifest.sha256'
    manifest_entries = {}
    for line in manifest.read_text().splitlines():
        checksum, name = line.split('  ', 1)
        assert digest(ROOT / name) == checksum, name
        manifest_entries[name] = checksum
    stored = json.loads((LAB / 'layout-family-results.json').read_text())
    seen_normal = defaultdict(list)
    seen_rotated = defaultdict(list)
    truth_by_input = defaultdict(list)
    aggregate, upright = defaultdict(Counter), defaultdict(Counter)
    cells = 0
    differences = []
    cases = {}
    for family in FAMILIES:
        cases[family] = {}
        for scenario in SCENARIOS:
            stats = defaultdict(Counter)
            expected_words, expected_gold, empty = expected_fixture(family, scenario)
            truth = [(kind, label, value) for _, kind, label, value, _ in expected_gold]
            for angle in ANGLES:
                p = subject.generate(family, scenario, angle)
                assert Counter(p.words) == expected_words
                assert p.gold == expected_gold and p.empty == empty and not p.prior
                text, boxes = p.observation()
                rotated = [pixel_turn(rect, angle, *p.size) for rect in boxes]
                assert rotated == [subject.turn(rect, angle, *p.size) for rect in boxes]
                restored = [subject.restore(rect, angle, *p.size) for rect in rotated]
                assert restored == boxes
                assert subject.normalized(p, angle) == (text, boxes)
                rotated_size = p.size if angle % 180 == 0 else p.size[::-1]
                assert all(rect is None or 0 <= rect[0] < rect[2] <= rotated_size[0]
                           and 0 <= rect[1] < rect[3] <= rotated_size[1] for rect in rotated)
                cells += sum(rect is not None for rect in boxes)
                seen_rotated[observation_key(text, rotated)].append(p.id)
                if angle == 0:
                    seen_normal[observation_key(text, boxes)].append(p.id)
                    truth_by_input[observation_key(text, boxes)].append((p.id, truth))
                out = {key: run(text, restored) for key, run in METHODS.items()}
                for key in METHODS:
                    m = measure(truth, out[key], out['46a'], empty)
                    stats[key].update(m)
                    aggregate[key].update(m)
                    if angle == 0:
                        upright[key].update(m)
            cases[family][scenario] = dict(stats)
            for method, measured in stats.items():
                assert dict(stored[family][scenario][method]) == {k: measured[k]
                        for k in ('tp', 'fp', 'fn', 'new_fp')}
    assert len(seen_normal) == 24 and len(seen_rotated) == 96
    for entries in truth_by_input.values():
        if len(entries) > 1:
            (a, a_truth), (b, b_truth) = entries
            assert a_truth != b_truth
            differences.append({'pages': [a, b], 'shared_gold': len(set(a_truth) & set(b_truth)),
                                'gold_a': a_truth, 'gold_b': b_truth})
    probes = [
        fresh_probe('single_empty_with_unowned_note', [('City',40,50),('Velar',40,105)], [], [0]),
        fresh_probe('single_visible_refusal', [('City',40,50),('not provided',40,105)], [], [0]),
        fresh_probe('close_independent_columns', [('City',40,50),('Bank',100,50),('Orbella',100,105)],
                    [('БАНК',1,2)], [0]),
        fresh_probe('equal_total_fp_replaced', [('Город',40,50),('Мивар',40,85),('Велар',40,105),
                    ('Лумир',40,145),('Банк',620,50),('Мивар',620,85),('Велар',620,105),
                    ('Зетфонд',620,145)], [('ГОРОД',0,3),('БАНК',4,7)], []),
    ]
    for probe in probes[:3]:
        assert probe['stats']['46a']['fp'] == 0
        assert probe['stats']['local']['new_fp'] == probe['stats']['joined']['new_fp'] == 1
    p = probes[3]['stats']
    assert p['46a']['fp'] == p['local']['fp'] == p['joined']['fp'] == 2
    assert p['local']['new_fp'] == p['joined']['new_fp'] == 2
    baseline_paths = [ROOT / 'scripts/ner/cpu90_candidate' / f for f in
                      ['columns.py', 'anchor.py', 'structure.py', 'fields.txt', 'literals.py']]
    baseline_paths += [ROOT / 'scripts/ner/cpu90_orientation.py', ROOT / 'scripts/score.py']
    return {'manifest_sha256': digest(manifest), 'manifest_verified_entries': len(manifest_entries),
            'baseline_files': {str(p.relative_to(ROOT)): digest(p) for p in baseline_paths},
            'geometry_checks': cells, 'annotated_cases': 27, 'rotated_cases': 108,
            'unique_normalized_observations': len(seen_normal), 'unique_rotated_observations': len(seen_rotated),
            'duplicates': differences, 'aggregate': aggregate, 'upright_only': upright,
            'scenarios': cases, 'negative_probes': probes}


if __name__ == '__main__':
    result = audit()
    print(json.dumps(result, indent=2, ensure_ascii=False))
