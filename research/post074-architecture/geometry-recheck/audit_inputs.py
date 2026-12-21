"""Count actual observations in the frozen 50-case study, independent of case names."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB))
from geometry import FACTORS, LEVELS, fixture


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def common_pixels(a, b):
    return (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
            max(0, min(a[3], b[3]) - max(a[1], b[1])))


def audit():
    saved = json.loads((LAB / "geometry-results.json").read_bytes())
    grouped = defaultdict(list)
    records = []
    for factor in FACTORS:
        for level in LEVELS[factor]:
            page = fixture(factor, level)
            text, boxes = page.observation()
            angle = level % 360 if factor == "rotation" else 0
            linked = sorted((kind, key, value) for _, kind, key, value, _ in page.gold)
            raw = digest((text, boxes, page.size))
            call = digest((text, boxes, page.size, page.prior, angle))
            saved_row = saved[len(records)]
            assert (factor, level) == (saved_row["factor"], saved_row["level"])
            pixels = sum(common_pixels(a, b) for (_, a), (_, b) in combinations(page.words, 2))
            grouped[call].append([factor, level])
            records.append(dict(factor=factor, level=level, normalized=raw, call=call,
                                output=digest(saved_row["methods"]), truth=digest(linked),
                                angle=angle, word_intersection_area=pixels))
    duplicates = [v for v in grouped.values() if len(v) > 1]
    assert len(records) == 50 and len(duplicates) == 1
    repeated = [r for r in records if len(grouped[r["call"]]) > 1]
    assert len({r["truth"] for r in repeated}) == len({r["output"] for r in repeated}) == 1
    return dict(records=records, normalized_count=len({r["normalized"] for r in records}),
                distinct_calls=len(grouped), duplicates=duplicates,
                positive_intersections=sum(r["word_intersection_area"] > 0 for r in records),
                input_file=sha256((LAB / "geometry.py").read_bytes()).hexdigest(),
                results_file=sha256((LAB / "geometry-results.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, sort_keys=True, indent=2))
