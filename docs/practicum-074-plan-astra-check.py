"""Reproduce the static Astra review of the pinned 074 plan. Standard library only."""
from collections import Counter
from decimal import Decimal
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
MANIFEST = "7ef08639fca8ae0b916493e6928b392eb5d8beffdf7bd6184eaaaece03be2a16"
REFERENCES = {
    "practicum-073-plan-fix.json": "94cb8d45bd620ae83a826a2fd1279965b98a31618e3e7dbfe9781da22bd8047d",
    "practicum-073-plan.md": "bcefba63152d2ea2b3b42d1e7c4aa39f9ca49ae2308b9523ef8683706a5c176a",
    "evidence/practicum-073-fix/results.json": "80fe3e83e50791208871e05eee3d62503e9738959d44f7da9114bf5ec721e382",
}
BUILD = "practicum-074-plan-build.py"
CHECK = "practicum-074-plan-check.py"
DATA = "practicum-074-plan.json"


def verify_inputs():
    manifest = DOC / "practicum-074-plan.sha256"
    assert sha256(manifest.read_bytes()).hexdigest() == MANIFEST
    files = [line.split("  ") for line in manifest.read_text().splitlines()]
    assert len(files) == len({p for _, p in files}) == 7
    for digest, path in files:
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    for path, digest in REFERENCES.items():
        assert sha256((DOC / path).read_bytes()).hexdigest() == digest, path


def slots():
    # Each entry binds a numerical ID to a boundary, independently of JSON metadata.
    for number in range(1, 31):
        row, col = divmod(number - 1, 5)
        main = ("2", "-2.1", "-2", "-2.1", "2.1", "8")[row]
        extra = (("-2", "2.1"), (), ("2", "-2.1"), ("2.1",), ("2", "-2", "-2.1"), ("-8",))[row]
        for val in (main, *extra):
            key = f"074.{number:02d}" + ("" if val == main else "-" + val)
            yield key, (row + 1, "ABCDE"[col], F(val), val == main)


def grid(spec):
    a, b = spec["origin"]
    dx, dy = spec["step"]
    w, h = spec["box_size"]
    return tuple((a+i*dx, b+j*dy, a+i*dx+w, b+j*dy+h)
                 for j in range(spec["lines"]) for i in range(spec["words_per_line"]))


def words(base, card):
    # Only the first XML rectangle is stored. Infer the movement from it, never from delta_px.
    first = tuple(map(F, card["probe_box_px"]))
    if card["row"] != 6:
        return (first, *base[1:])
    delta = tuple(v - u for u, v in zip(base[0], first))
    assert delta[:2] == delta[2:]
    return tuple(tuple(u + d for u, d in zip(rect, delta)) for rect in base)


def points(rect):
    assert all(v == int(v) for v in rect)
    a, b, r, s = map(int, rect)
    return {(x, y) for y in range(b, s) for x in range(a, r)}


def overlaps(base, other):
    # Count unit cells in the half-open rectangles. A different word can cover the same cell.
    left, right = tuple(map(points, base)), tuple(map(points, other))
    assert len(left) == len(right) == 120
    paired = Counter(str(F(len(a & b), len(a | b))) for a, b in zip(left, right))
    a, b = set().union(*left), set().union(*right)
    return dict(by_id=dict(paired), intersection=len(a & b), union=len(a | b),
                union_iou=str(F(len(a & b), len(a | b))))


def decimal_float(value):
    return float(str(Decimal(value.numerator) / Decimal(value.denominator)))


def bounds(rects, page, cast):
    return all(-2 <= cast(r[j]) < cast(r[j+2]) <= page[j]+2 for r in rects for j in (0, 1))


def check_cards(plan):
    section = (DOC / "cpu90-cycle19/astra/roadmap.md").read_text().split('id="t074"')[1].split('id="t075"')[0]
    road = re.findall(r"Astra (074\.\d{2})\W+(допуск|отказ)", section)
    assert len(road) == len(dict(road)) == 30
    assert plan["dpi"] == 150 and F(plan["px_per_pt"]) == F(150, 72)
    base = grid(plan["base_words"])
    assert plan["base_words"]["literal"] == "I"
    assert base == tuple((x, y, x+4, y+8) for y in range(100, 260, 40) for x in range(100, 1000, 30))
    specs = dict(slots())
    assert set(dict(road)) == {k for k, spec in specs.items() if spec[-1]}
    counts, records, seen, duplicates = {}, {}, {}, {}
    for group, n in (("primary", 30), ("supplementary", 45)):
        assert len(plan[group]) == n
        counts[group] = Counter()
        for c in plan[group]:
            key = c["id"]
            row, style, value, main = specs[key]
            assert key not in records and main == (group == "primary")
            axes = {"A": "x", "B": "y", "C": "x", "D": "y", "E": "xy"}[style]
            page = tuple(c["raster_px"])
            assert page == ((1800, 1200) if style in "AB" else (1200, 1800) if style in "CD" else (1500, 1500))
            assert (c["row"], c["style"], c["axes"], F(c["delta_px"])) == (row, style, axes, value)
            pt = tuple(map(F, c["xml_page_pt"]))
            err = tuple(p * 150 / 72 - n for p, n in zip(pt, page))
            fp = tuple(decimal_float(p) * 150 / 72 - n for p, n in zip(pt, page))
            rects = words(base, c)
            for j, axis in enumerate("xy"):
                active = axis in axes
                assert err[j] == (value if active and row <= 2 else 0), key
                for i, (src, dst) in enumerate(zip(base, rects)):
                    low, high = src[j], src[j+2]
                    if active and row == 6:
                        low, high = low + value, high + value
                    if active and i == 0 and row in (3, 4):
                        low = value
                    if active and i == 0 and row == 5:
                        high = page[j] + value
                    assert (dst[j], dst[j+2]) == (low, high), key
            size_ok = max(map(abs, err)) <= 2
            bounds_ok = bounds(rects, page, F)
            assert (size_ok, bounds_ok) == (max(map(abs, fp)) <= 2, bounds(rects, page, decimal_float)), key
            layer = size_ok and bounds_ok
            assert (size_ok, bounds_ok, layer) == (c["expected_size_ok"], c["expected_word_bounds_ok"], c["expected_layer"]), key
            if main:
                assert layer == (dict(road)[key] == "допуск"), key
            counts[group]["pass" if layer else "word_fail" if size_ok else "size_fail"] += 1
            signature = page, pt, rects
            if signature in seen:
                duplicates[key] = seen[signature]
            seen[signature] = key
            mask = overlaps(base, rects) if layer and row in (1, 2, 6) else None
            expected = ("0" if row == 6 else "1") if mask else None
            if mask:
                assert mask["by_id"] == {expected: 120} and mask["union_iou"] == expected
            assert c["mask_iou"] == expected
            assert c["expected_mask_pass"] is (None if not mask else F(expected) >= F(1, 2))
            records[key] = dict(page_error_px=list(map(str, err)), float_error_px=fp,
                                first=c["probe_box_px"], size_ok=size_ok,
                                bounds_before_clip=bounds_ok if size_ok else "skipped",
                                layer=layer, mask=mask)
    assert len(records) == 75 and len(seen) == 70 and len(duplicates) == 5
    assert Counter(c["mask"]["union_iou"] for c in records.values() if c["mask"]) == {"0": 10, "1": 10}
    return dict(decisions=counts, distinct_inputs=len(seen), repeated_inputs=duplicates,
                controls_in_json_only=[k for k in records if specs[k][0] == 4 and not specs[k][-1]],
                reference=overlaps(base, base), cards=records)


def short_controls():
    # 073 uses row-major placement of ink. Only the two rectangles move in these examples.
    traces = json.loads((DOC / "evidence/practicum-073-fix/results.json").read_text())
    previous = {t["id"]: t for t in traces}
    result = {}
    for c in json.loads((DOC / "practicum-073-plan-fix.json").read_text())["cases"]:
        if c["id"] not in ("073.11", "073.16"):
            continue
        trace = previous[c["id"]]
        assert trace["words"] == len(c["words"]) == 2
        assert trace["erase_trace"]["rectangles"] == trace["expanded"] == c["expanded"]
        inside = sorted(set().union(*map(points, c["words"])), key=lambda p: p[::-1])
        ink = set(inside[:c["dark_inside"]]) | {(x, 0) for x in range(c["dark_outside"])}
        assert len(ink) == c["dark_total"] == 10000 and c["canvas"] == [1800, 600]
        zones = set().union(*map(points, c["expanded"]))
        samples = []
        for dx, dy in ((0, 0), (1, 0), (8, 0), (0, 8)):
            left = sum((x-dx, y-dy) not in zones for x, y in ink)
            samples.append(dict(dx=dx, dy=dy, residual=left, layer=left <= 300))
        assert samples[0]["residual"] == c["dark_outside"] == trace["remaining"]
        assert samples[0]["layer"] == trace["accepted"]
        assert trace["total"] == len(ink)
        result[c["id"]] = samples
    assert len(result) == 2
    return result


def threshold_examples(base):
    # Optional isolated mask tests. These are not part of the 75 inputs.
    result = {}
    for width in (1, 2, 3):
        test = tuple((x, y, x + width, b) for x, y, _, b in base)
        row = overlaps(base, test)
        value = F(row["union_iou"])
        assert row["by_id"] == {str(value): 120} and value == F(width, 4)
        result[width] = dict(row, inclusive=value >= F(1, 2), strict=value > F(1, 2))
    return result


def json_only(plan):
    """Distinguish integrity of one pinned file from semantic verification."""
    c = plan["primary"][25]
    assert c["id"] == "074.26"
    c["probe_box_px"] = ["100", "100", "104", "108"]
    with tempfile.TemporaryDirectory() as name:
        docs = Path(name) / "docs"
        docs.mkdir()
        for path in (BUILD, CHECK):
            (docs / path).write_bytes((DOC / path).read_bytes())
        (docs / DATA).write_text(json.dumps(plan))
        codes = [subprocess.run([sys.executable, "-B", *args], cwd=docs, capture_output=True).returncode
                 for args in ([BUILD, "--check"], [CHECK])]
        assert codes == [1, 0]
        return dict(id=c["id"], probe=c["probe_box_px"], build_check_exit=codes[0], static_check_exit=codes[1])


def sensitivity():
    """Test both semantic checks after rebuilding in isolation. Never modify the pinned files."""
    examples = [
        ("lost_shift", "box[j]+delta[j % 2]", "box[j]", "074.26"),
        ("cross_word", "step=[30,40]", "step=[8,40]", "074.26"),
        ("early_clip", "box[j] = q", "box[j] = 0 if q == -2 else q", "074.11"),
        ("lost_y", "d if axis in axes", 'd if axis in axes and not (style=="E" and axis=="y")', "074.30"),
    ]
    results = {}
    for label, src, dst, example in examples:
        with tempfile.TemporaryDirectory() as name:
            docs = Path(name) / "docs"
            docs.mkdir()
            source = (DOC / BUILD).read_text()
            assert source.count(src) == 1
            (docs / BUILD).write_text(source.replace(src, dst))
            (docs / CHECK).write_bytes((DOC / CHECK).read_bytes())
            checks = []
            for args in ([BUILD], [BUILD, "--check"], [CHECK]):
                proc = subprocess.run([sys.executable, "-B", *args], cwd=docs, capture_output=True, check=True)
                checks.append(proc.returncode)
            altered = json.loads((docs / DATA).read_text())
            card = next(c for c in altered["primary"] if c["id"] == example)
            base = grid(altered["base_words"])
            detail = dict(id=example, replace=[src, dst], author_exit_codes=checks,
                          grid_step=altered["base_words"]["step"], probe=card["probe_box_px"],
                          nominal_mask=card["mask_iou"])
            if card["row"] == 6:
                detail["measured"] = overlaps(base, words(base, card))
            try:
                check_cards(altered)
            except AssertionError:
                detail["astra_rejected"] = True
            else:
                raise AssertionError(label)
            results[label] = detail
    assert results["lost_shift"]["measured"]["union_iou"] == "1"
    assert results["cross_word"]["measured"]["union_iou"] == "29/31"
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    verify_inputs()
    plan = json.loads((DOC / DATA).read_text())
    audit = check_cards(plan)
    audit.update(manifest=MANIFEST, inputs_073=REFERENCES, short_examples=short_controls(),
                 threshold_examples=threshold_examples(grid(plan["base_words"])),
                 mutations=sensitivity(), json_only=json_only(plan), verdict="REPAIR")
    verify_inputs()
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2))
