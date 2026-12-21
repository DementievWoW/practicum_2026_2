"""Reproduce the 074 regression on both frozen harnesses and check the fixed data.

Usage: python3 -B docs/practicum-074-fix-confirm.py [directory_with_archives]
Only synthetic XML and masks. No author mutation flags or Astra helpers.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import sys
import tarfile
from collections import Counter, deque
from fractions import Fraction as Q
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET

from PIL import Image


ARCHIVES = {
    "073-fix": "941f6d22f48a480a8308166b180ec0b847e546f33c1c390a10967c018bea4cb5",
    "074-plan-fix": "77f0bd9410a6e6ee2b3af6dc1ff607fb2c74a103eb68927cef06994948f19057",
    "074": "a3c080a3d55d9925985afb9c98e000b7cd31448a532d54b2cb3fdb273708bb84",
    "074-fix": "9663a2a593afb447724d95a2c94f702ce4fb2fb124e26a5973f8c5c69cbac39e",
}
SHORT = Path("docs/evidence/practicum-073-fix")
LONG = Path("docs/evidence/practicum-074-fix")
GRID = [(x, y, x + 4, y + 8) for y in (100, 140, 180, 220) for x in range(100, 1000, 30)]


def local_only(event, args):
    if event.startswith(("subprocess.", "socket.", "os.system", "os.exec", "os.posix_spawn")):
        raise RuntimeError(event)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def files(root):
    return {p.relative_to(root).as_posix(): sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()}


def unpack(source, tmp):
    for version, expected in ARCHIVES.items():
        path = source / f"cpu90-luna-{version}.tar.gz"
        assert sha(path.read_bytes()) == expected, version
        with tarfile.open(path) as archive:
            assert all(m.isfile() or m.isdir() for m in archive)
            archive.extractall(tmp / version, filter="data")
    fixed = tmp / "074-fix"
    manifest = "docs/practicum-074-fix.sha256"
    rows = (fixed / manifest).read_text().splitlines()
    hashes = files(fixed)
    hashes.pop(manifest)
    assert len(rows) == len(hashes) == 120
    assert all(hashes[line[66:]] == line[:64] for line in rows)
    assert {line[66:] for line in rows} == set(hashes)
    for name in hashes:
        if name.startswith(str(SHORT)) or name in {
            "scripts/ner/cpu90_runtime.py", "scripts/ner/v3_ocr.py", "scripts/ner/cpu90_pages.py"
        }:
            assert sha((tmp / "073-fix" / name).read_bytes()) == hashes[name]
    plan = "docs/practicum-074-plan.json"
    assert sha((tmp / "074-plan-fix" / plan).read_bytes()) == hashes[plan]
    assert sha((tmp / "074/scripts/ner/cpu90_pages.py").read_bytes()) == hashes["scripts/ner/cpu90_pages.py"]
    return fixed


def read_layer(raw):
    page = ET.fromstring(raw).find(".//{*}page")
    dims = tuple(Q(page.get(k)) * 25 / 12 for k in ("width", "height"))
    lines = page.findall(".//{*}line")
    boxes = [tuple(Q(w.get(k)) for k in ("xMin", "yMin", "xMax", "yMax"))
             for w in page.findall(".//{*}word")]
    text = "\n".join(" ".join(w.text for w in line.findall("{*}word")) for line in lines)
    return dims, boxes, text


def integer_boxes(boxes):
    return [(math.floor(x), math.floor(y), math.ceil(r), math.ceil(b)) for x, y, r, b in boxes]


def pixels(boxes):
    return {(i, j) for x, y, r, b in boxes for i in range(x, r) for j in range(y, b)}


def bitmap(path, size, dark=False):
    with Image.open(path) as im:
        assert im.size == size
        raw = im.convert("L").tobytes()
    pattern = rb"[\x00-\x95]" if dark else rb"\xff"
    return {(m.start() % size[0], m.start() // size[0]) for m in re.finditer(pattern, raw)}


def iou(a, b):
    common, union = len(a & b), len(a | b)
    return dict(intersection=common, union=union, iou=str(Q(common, union)))


def check_long(root, calls, records):
    plan = json.loads((root / "docs/practicum-074-plan.json").read_bytes())
    counts, moved, still, unique, controls = Counter(), {}, set(), set(), {}
    source = pixels(GRID)
    unchanged = []
    for group in ("primary", "supplementary"):
        for case in plan[group]:
            key = case["id"]
            rec = records[key]
            raw, png, size, (parsed, projected, trace) = calls.popleft()
            unique.add(raw)
            assert raw == (root / LONG / "xml" / (key + ".xml")).read_bytes()
            assert sha(raw) == rec["xml_sha256"]
            assert list(size) == case["raster_px"]
            path = root / LONG / "masks" / ("source-" + case["style"] + ".png")
            assert png == path.read_bytes() and sha(png) == rec["source_sha256"]
            if path not in controls:
                controls[path] = bitmap(path, size)
            assert controls[path] == source and len(source) == 3840
            dims, boxes, text = read_layer(raw)
            delta = [a - b for a, b in zip(dims, size)]
            assert all(abs(abs(d) - f) < 1e-10 for d, f in zip(delta, rec["page_error_abs_px"], strict=True))
            assert boxes[0] == tuple(map(Q, case["probe_box_px"]))
            dx, dy = [int(Q(case["delta_px"])) if s in case["axes"] and case["row"] == 6 else 0
                      for s in "xy"]
            expected = [(x + dx, y + dy, r + dx, b + dy) for x, y, r, b in GRID]
            if case["row"] != 6:
                expected[0] = boxes[0]
            assert boxes == expected
            assert text == "\n".join([" ".join(["I"] * 30)] * 4)
            sized = max(map(abs, delta)) <= 2
            bounded = all(-2 <= b[k] < b[k+2] <= size[k]+2 for b in boxes for k in (0, 1))
            assert (sized, bounded) == (rec["size_ok"], rec["word_bounds"])
            ok = sized and bounded
            assert ok == (parsed is not None) == rec["accepted"] == case["expected_layer"]
            assert trace["events"] == rec["route"] == ["pdftoppm", "pdftotext"] + ([] if ok else ["stub"])
            assert trace["ink"] == trace["histogram"] == []
            assert rec["projection"] == projected
            counts[group, "accepted" if ok else "size" if not sized else "bounds"] += 1
            if not ok:
                assert projected == rec["parser_positions"] == []
                continue
            rounded = integer_boxes(boxes)
            positions = [None] * len(text)
            positions[::2] = rounded
            assert parsed == (text, positions)
            assert rec["parser_positions"] == [list(v) if v else None for v in positions]
            assert projected == [[max(0, x), max(0, y), min(r, size[0]), min(b, size[1])]
                                 for x, y, r, b in rounded]
            if case["mask_iou"] is not None:
                # The harness uses the source twice for size-only cases.
                # Reconstruct the second operand from actual projected words too.
                score = iou(source, pixels(projected))
                assert rec["mask"] == score and score["iou"] == case["mask_iou"]
                if case["row"] != 6:
                    assert score["iou"] == "1"
                    unchanged.append(key)
            if case["row"] != 6:
                continue
            base_xml, base_png, canvas, (layer, fixed, audit) = calls.popleft()
            still.add(base_xml)
            assert base_xml == (root / LONG / "xml" / (key + "-stationary.xml")).read_bytes()
            assert sha(base_xml) == rec["stationary_xml_sha256"]
            assert (base_png, canvas) == (png, size)
            assert read_layer(base_xml) == (dims, GRID, text)
            assert layer[0] == text and layer[1][::2] == GRID and layer[1][1::2] == [None] * 119
            assert fixed == list(map(list, GRID)) and audit["events"] == ["pdftoppm", "pdftotext"]
            assert audit["ink"] == audit["histogram"] == []
            assert bitmap(root / LONG / "masks" / (key + ".png"), size) == pixels(projected)
            scores = Counter(iou(pixels([a]), pixels([b]))["iou"] for a, b in zip(fixed, projected, strict=True))
            assert scores == {"0": 120} and rec["paired_zero"] == 120
            assert rec["mask"] == dict(intersection=0, union=7680, iou="0")
            assert iou(source, pixels(fixed)) == rec["stationary_control"] == dict(intersection=3840, union=3840, iou="1")
            moved[key] = {"shift": [dx, dy], "word_iou": scores, "union": rec["mask"],
                          "stationary": rec["stationary_control"]}
    assert len(unique) == 75 and len(still) == 3 and len(moved) == len(unchanged) == 10
    split = {g: {v: counts[g, v] for v in ("accepted", "size", "bounds")} for g in ("primary", "supplementary")}
    assert split == {"primary": dict(accepted=15, size=5, bounds=10),
                     "supplementary": dict(accepted=40, size=5, bounds=0)}
    return dict(unique_inputs=len(unique), decisions=split, pairs=moved, unique_stationary_xml=len(still),
                size_only_projected_iou_one=unchanged,
                projected_words=sum(c["accepted"] * 120 for c in split.values()))


def check_short(root, calls, records):
    result = {}
    for key in ("073.11", "073.16"):
        path = root / SHORT / "png" / (key + ".png")
        dims, original, text = read_layer((root / SHORT / "xml" / (key + ".xml")).read_bytes())
        ink = bitmap(path, (1800, 600), dark=True)
        assert len(ink) == 10000
        for d in (0, 8):
            xml, png, size, (parsed, projected, trace) = calls.popleft()
            assert png == path.read_bytes() and dims == size == (1800, 600)
            boxes = [(x+d, y, r+d, b) for x, y, r, b in integer_boxes(original)]
            assert read_layer(xml) == (size, boxes, text)
            assert all(b-y == 4 for x, y, r, b in boxes)
            zones = [(x-2, y-2, r+3, b+3) for x, y, r, b in boxes]
            outside = len(ink - pixels(zones))
            keep = 100 * outside <= 3 * len(ink)
            assert (parsed is not None) == keep
            assert projected == (list(map(list, boxes)) if keep else [])
            assert trace["ink"] == [{"actual": boxes, "input": boxes}]
            assert trace["histogram"] == [len(ink), outside]
            assert trace["events"] == ["pdftoppm", "pdftotext"] + ([] if keep else ["stub"])
            saved = records[key][str(d)]
            assert (saved["residual"], saved["total"], saved["accepted"]) == (outside, len(ink), keep)
            result[f"{key}+{d}"] = {"residual": outside, "accepted": keep}
    assert [v["residual"] for v in result.values()] == [300, 348, 301, 349]
    return result


def inject(suite, fixed, key, out):
    """Run the same fault in the old and new harness, below their own spies."""
    pages = suite["pages"]
    parse, cover = pages.parse_layer, pages.covers_ink
    target = (fixed / LONG / "xml" / (key + ".xml")).read_bytes() if key != "073.11" else None
    short_png = (fixed / SHORT / "png/073.11.png").read_bytes()
    changes = []

    def modify_xml(raw, *args):
        response = parse(raw, *args)
        if raw != target:
            return response
        text, before = response
        after = list(before)
        if key == "074.01":
            assert before[-1] == (970, 220, 974, 228)
            after[-1] = (971, 220, 975, 228)
        elif key == "074.11":
            assert before[0][0] == -2
            after[0] = (0, *before[0][1:])
        else:
            assert key == "074.26"
            for j in range(0, len(before), 2):
                x, y, r, b = before[j]
                after[j] = (x-8, y, r-8, b)
            assert after[::2] == GRID
        diffs = [i for i in range(len(before)) if before[i] != after[i]]
        first = diffs[0]
        changes.append(dict(count=len(diffs), first_word=first//2,
                            before=before[first], after=after[first]))
        if key == "074.26":
            changes[-1].update(iou_before=iou(pixels(GRID), pixels(before[::2])),
                               iou_after=iou(pixels(GRID), pixels(after[::2])))
        return text, after

    def modify_ink(raw, boxes):
        if key != "073.11" or raw != short_png or boxes[0][0] != 68:
            return cover(raw, boxes)
        assert boxes[1] == (68, 160, 1318, 164)
        updated = [boxes[0], (60, 160, 1310, 164)]
        counts = []
        histogram = Image.Image.histogram

        def watch(im, *args, **kwargs):
            counts.append(len(re.findall(rb"[\x00-\x95]", im.tobytes())))
            return histogram(im, *args, **kwargs)

        with patch.object(Image.Image, "histogram", watch):
            ok = cover(raw, updated)
        assert counts == [10000, 324] and not ok
        changes.append(dict(count=1, first_word=1, before=boxes[1], after=updated[1],
                            measured=counts, accepted=ok))
        return ok

    with patch.object(pages, "parse_layer", modify_xml), patch.object(pages, "covers_ink", modify_ink):
        try:
            suite["run"](out)
        except AssertionError as error:
            reason = ("ink_residual", key, 8) if key == "073.11" else ("parser_positions", key)
            assert error.args == (reason,), (key, error.args)
        else:
            reason = None
    assert len(changes) == 1, (key, changes)
    return changes[0], reason


def regression_073(tmp):
    # Use only saved synthetic PNG and XML, without running a PDF renderer.
    root = tmp / "073-fix"
    scripts = root / "scripts/ner/cpu90_073_fix"
    sys.path.insert(0, str(scripts))
    target = tmp / "controls-073"
    for folder in ("xml", "png"):
        (target / folder).mkdir(parents=True)
        for item in (root / SHORT / folder).iterdir():
            (target / folder / item.name).write_bytes(item.read_bytes())
    inputs = files(target)
    for script in ("controls.py", "test_repair.py"):
        runpy.run_path(str(scripts / script))["main"](target)
    actual, original = files(target), files(root / SHORT)
    assert all(original[p] == h for p, h in actual.items())
    generated = sorted(actual.keys() - inputs.keys())
    assert len(inputs) == 60 and len(generated) == 17
    return {"inputs": len(inputs), "identical_outputs": generated}


def confirm(source, tmp):
    fixed = unpack(source, tmp)
    sys.path.insert(0, str(fixed / "scripts/ner/cpu90_074_fix"))
    new = runpy.run_path(str(fixed / "scripts/ner/cpu90_074_fix/experiment.py"))
    old = runpy.run_path(str(tmp / "074/scripts/ner/cpu90_074/experiment.py"))
    assert Path(new["pages"].__file__).resolve() == fixed / "scripts/ner/cpu90_pages.py"
    original = files(tmp / "074/docs/evidence/practicum-074")
    assert len(original) == 91
    reference = files(fixed / LONG)
    assert all(reference[p] == h for p, h in original.items() if p != "results.json")
    calls = deque()
    route = new["checked"].route

    def observe(xml, png, size, *args):
        response = route(xml, png, size, *args)
        calls.append((xml, png, size, response))
        return response

    with patch.object(new["checked"], "route", observe):
        new["run"](tmp / "positive")
    assert len(calls) == 89
    assert files(tmp / "positive") == {p: h for p, h in reference.items() if p != "mutations.json"}
    records = json.loads((tmp / "positive/results.json").read_bytes())
    long = check_long(fixed, calls, records)
    short = check_short(fixed, calls, records["short"])
    assert not calls
    probes = {}
    for key in ("074.01", "074.11", "074.26", "073.11"):
        previous = tmp / ("old-" + key)
        change, missed = inject(old, fixed, key, previous)
        assert missed is None and files(previous) == original
        repeated, reason = inject(new, fixed, key, tmp / ("fix-" + key))
        assert repeated == change and reason is not None
        probes[key] = dict(mutation=change, original_identical_files=len(original), fix_rejected_at=reason)
    return dict(archives=ARCHIVES, long=long, short=short, differential=probes,
                controls_073=regression_073(tmp))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    sys.addaudithook(local_only)
    source = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.home() / ".local/state"
    with TemporaryDirectory() as work:
        print(json.dumps(confirm(source, Path(work)), sort_keys=True, indent=2))
