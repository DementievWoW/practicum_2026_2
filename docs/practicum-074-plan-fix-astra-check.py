"""Static review of the 074 plan. Reads saved synthetic XML and masks, no OCR."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from PIL import Image

DOC = Path(__file__).resolve().parent
STATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".local/state"
PLAN = "practicum-074-plan.json"
BUILD = "practicum-074-plan-build.py"
CHECK = "practicum-074-plan-check.py"
PIN = "77f0bd9410a6e6ee2b3af6dc1ff607fb2c74a103eb68927cef06994948f19057"
PREVIOUS = "20d3d2fe0a6b50fbeea1cfd3d4c656215a3094cb4781ab40b1e8a412a73902d0"


def pinned(name, digest):
    value, path = (DOC / f"practicum-074-plan-{name}-archive.sha256").read_text().split()
    archive = STATE / Path(path).name
    assert sha256(archive.read_bytes()).hexdigest() == value == digest
    return archive


def unpack(root):
    with tarfile.open(pinned("fix", PIN)) as archive:
        assert all(m.isfile() or m.isdir() for m in archive)
        assert len(archive.getnames()) == len(set(archive.getnames()))
        archive.extractall(root, filter="data")
    sums = root / "SHA256SUMS"
    listed = {root / line.split()[1] for line in sums.read_text().splitlines()}
    assert listed == {p for p in root.rglob("*") if p.is_file()} - {sums}
    for p in listed:
        if p.parent == root:
            continue
        assert p.read_bytes() == (DOC.parent / p.relative_to(root)).read_bytes(), p
    assert (root / "REPORT.md").read_bytes() == (root / "docs/practicum-074-plan-fix.md").read_bytes()
    subprocess.run(["bash", "repeat.sh"], cwd=root, stdout=subprocess.PIPE, check=True)
    subprocess.run(["sha256sum", "--quiet", "-c", sums.name], cwd=root, check=True)
    return {"archive_sha256": PIN, "files": len(listed), "manifest_sha256": sha256(sums.read_bytes()).hexdigest()}


def grid(spec):
    x, y = spec["origin"]
    dx, dy = spec["step"]
    w, h = spec["box_size"]
    return tuple((x+i*dx, y+j*dy, x+i*dx+w, y+j*dy+h)
                 for j in range(spec["lines"]) for i in range(spec["words_per_line"]))


def geometry(card, base):
    # Derive the entire word grid from the actual first rectangle for internal shifts.
    first = tuple(map(F, card["probe_box_px"]))
    boxes = (first, *base[1:])
    if card["row"] == 6:
        dx, dy = first[0]-base[0][0], first[1]-base[0][1]
        boxes = tuple((x+dx, y+dy, r+dx, b+dy) for x, y, r, b in base)
        assert boxes[0] == first
    return tuple(card["raster_px"]), tuple(map(F, card["xml_page_pt"])), boxes


def bits(boxes):
    # Each scanline is a bitset. OR counts covered columns only once.
    rows = {}
    for rect in boxes:
        x, y, r, b = map(int, rect)
        assert (x, y, r, b) == rect and x >= 0 and y >= 0
        segment = ((1 << (r-x))-1) << x
        for line in range(y, b):
            rows[line] = rows.get(line, 0) | segment
    return rows


def iou(source, target):
    area = lambda q: (q[2]-q[0]) * (q[3]-q[1])
    by_id = Counter()
    for a, b in zip(source, target, strict=True):
        common = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
        by_id[str(F(common, area(a)+area(b)-common))] += 1
    left, right = bits(source), bits(target)
    pairs = [(left.get(i, 0), right.get(i, 0)) for i in left.keys() | right.keys()]
    intersection = sum((x & y).bit_count() for x, y in pairs)
    union = sum((x | y).bit_count() for x, y in pairs)
    return dict(by_id=dict(by_id), intersection=intersection, union=union, iou=str(F(intersection, union)))


def verify_plan(doc, plan, old):
    text = (doc / "cpu90-cycle19/astra/roadmap.md").read_text().split('id="t074"')[1].split('id="t075"')[0]
    rules = re.findall(r"Astra (074\.\d\d)\W+(допуск|отказ)", text)
    assert len(rules) == len(dict(rules)) == 30
    assert plan["primary"] == old["primary"] and plan["base_words"] == old["base_words"]
    assert plan["dpi"] == 150 and F(plan["px_per_pt"]) == F(25, 12)
    base = grid(plan["base_words"])
    assert plan["base_words"]["literal"] == "I" and len(base) == 120
    assert base == tuple((x, y, x+4, y+8) for y in range(100, 260, 40) for x in range(100, 1000, 30))
    changed = {a["id"]: b["id"] for a, b in zip(old["supplementary"], plan["supplementary"], strict=True) if a != b}
    assert changed == {f"074.{i}--2.1": f"074.{i}--1.9" for i in range(11, 16)}
    before = {geometry(c, base) for c in old["primary"] + old["supplementary"]}
    after, details = set(), {}
    counts = {"primary": Counter(), "supplementary": Counter()}
    shifted = {}
    for index, (key, result) in enumerate(rules):
        assert key == f"074.{index+1:02d}"
        row, col = divmod(index, 5)
        label = "ABCDE"[col]
        active = ("x", "y", "x", "y", "xy")[col]
        size = (1800, 1200) if col < 2 else (1200, 1800) if col < 4 else (1500, 1500)
        main = ("2", "-2.1", "-2", "-2.1", "2.1", "8")[row]
        additions = (("-2", "2.1"), (), ("2", "-1.9"), ("2.1",), ("2", "-2", "-2.1"), ("-8",))[row]
        for amount in (main, *additions):
            group = "primary" if amount == main else "supplementary"
            ident = key if amount == main else f"{key}-{amount}"
            c, = [v for v in plan[group] if v["id"] == ident]
            assert (c["row"], c["style"], c["axes"], F(c["delta_px"])) == (row+1, label, active, F(amount))
            physical = geometry(c, base)
            assert physical not in after, ident
            after.add(physical)
            raster, pt, boxes = physical
            assert raster == size and len(pt) == 2
            offsets = [p*150/72-n for p, n in zip(pt, size)]
            floating = [float(p)*150/72-n for p, n in zip(pt, size)]
            for j, axis in enumerate("xy"):
                delta = F(amount) if axis in active else 0
                assert offsets[j] == (delta if row < 2 else 0), ident
                for i, (src, dst) in enumerate(zip(base, boxes, strict=True)):
                    start, end = src[j], src[j+2]
                    if row == 5:
                        start, end = start+delta, end+delta
                    elif i == 0 and delta:
                        if row in (2, 3):
                            start = delta
                        if row == 4:
                            end = size[j]+delta
                    assert (dst[j], dst[j+2]) == (start, end), ident
            size_ok = max(map(abs, offsets)) <= 2
            assert size_ok == (max(map(abs, floating)) <= 2)
            ok = all(-2 <= b[j] < b[j+2] <= size[j]+2 for b in boxes for j in (0, 1))
            assert ok == all(-2 <= float(b[j]) < float(b[j+2]) <= size[j]+2 for b in boxes for j in (0, 1))
            layer = size_ok and ok
            assert (size_ok, ok, layer) == (c["expected_size_ok"], c["expected_word_bounds_ok"], c["expected_layer"])
            if group == "primary":
                assert layer == (result == "допуск")
            decision = "size_fail" if not size_ok else "pass" if ok else "word_fail"
            counts[group][decision] += 1
            details[ident] = dict(raster=raster, page_pt=c["xml_page_pt"], float_page_error=floating,
                                  first=c["probe_box_px"], decision=decision)
            expected = ("0" if row == 5 else "1") if row in (0, 1, 5) and layer else None
            assert c["mask_iou"] == expected
            assert c["expected_mask_pass"] is (None if expected is None else expected == "1")
            if expected is not None:
                score = iou(base, boxes)
                assert score["by_id"] == {expected: 120} and score["iou"] == expected
                if row == 5:
                    stationary = iou(base, base)
                    assert stationary["by_id"] == {"1": 120} and stationary["iou"] == "1"
                    shifted[ident] = dict(shifted=score, fixed_page_reference=stationary)
    assert len(plan["primary"]) == 30 and len(plan["supplementary"]) == 45
    assert (len(before), len(after), len(after-before), len(shifted)) == (70, 75, 5, 10)
    return dict(previous=len(before), unique=len(after), replacements=changed, decisions=counts,
                cards=details, mask_pairs=shifted)


def verify_short(doc, author):
    # Read the accepted pixels, so the 074 placement algorithm cannot define the answer.
    folder = DOC / "evidence/practicum-073-fix"
    manifest = DOC / "practicum-073-fix.sha256"
    assert sha256(manifest.read_bytes()).hexdigest() == "f4d82b48b3acf426e8f49b691ce77bd7b1888e0a968743e4587449deaada9b72"
    known = {name: digest for digest, name in (s.split() for s in manifest.read_text().splitlines())}

    def checked(rel):
        path = folder / rel
        assert sha256(path.read_bytes()).hexdigest() == known[str(path.relative_to(DOC.parent))]
        return path

    trace = {r["id"]: r for r in json.loads(checked("results.json").read_text())}
    old = json.loads((doc / "practicum-073-plan-fix.json").read_text())["cases"]
    report = {}
    for key, initial in (("073.11", 300), ("073.16", 301)):
        card, = [r for r in old if r["id"] == key]
        with Image.open(checked(f"png/{key}.png")) as page, Image.open(checked(f"masks/{key}.png")) as mask:
            assert page.mode == mask.mode == "L" and page.size == mask.size == (1800, 600)
            raw, ink = page.tobytes(), mask.tobytes()
        assert sha256(raw).hexdigest() == trace[key]["raster_sha256"]
        assert raw.translate(bytes([255]*150+[0]*106)) == ink
        total = ink.count(255)
        assert total == trace[key]["total"] == 10_000
        xml = ET.parse(checked(f"xml/{key}.xml"))
        words = [[F(w.get(k)) for k in ("xMin", "yMin", "xMax", "yMax")] for w in xml.iterfind(".//{*}word")]
        assert words == card["words"] and len(words) == 2
        variants = {}
        for label, vectors in {"base": [(0, 0)]*2, "both": [(8, 0)]*2, "first_only": [(8, 0), (0, 0)],
                               "opposite": [(-8, 0)]*2, "vertical": [(0, 8)]*2, "one_px": [(1, 0)]*2}.items():
            zones = []
            for box, (dx, dy) in zip(words, vectors, strict=True):
                assert all(n.denominator == 1 for n in box)
                x, y, r, b = map(int, box)
                margin = max(2, round(F(35, 100)*(b-y)))
                zones.append([x+dx-margin, y+dy-margin, r+dx+margin+1, b+dy+margin+1])
            assert zones[0][3] <= zones[1][1]
            assert all(0 <= x < r <= 1800 and 0 <= y < b <= 600 for x,y,r,b in zones)
            if label == "base":
                assert zones == card["expanded"] == trace[key]["erase_trace"]["rectangles"]
            covered = [sum(ink.count(255, j*1800+x, j*1800+r) for j in range(y,b)) for x,y,r,b in zones]
            left = total - sum(covered)
            variants[label] = dict(zones=zones, covered=covered, residual=left, keep=100*left <= 3*total)
        assert variants["base"]["residual"] == trace[key]["remaining"] == initial
        assert variants["both"]["residual"] == initial+48
        assert author["short"][key] == dict(dx=8, dy=0, original=initial, shifted=initial+48,
                                            original_pass=variants["base"]["keep"], shifted_pass=variants["both"]["keep"])
        report[key] = dict(mask=sha256(ink).hexdigest(), total=total, variants=variants)
    return report


def boundary_scores(base, author):
    narrow = {}
    for width in (1, 2, 3):
        value = iou(base, [(x, y, x+width, b) for x, y, _, b in base])
        assert value["by_id"] == {str(F(width, 4)): 120}
        assert value["iou"] == str(F(width, 4))
        value["pass"] = value["intersection"]*2 >= value["union"]
        assert value["pass"] == (width >= 2)
        narrow[str(width)] = value
    assert author["thresholds"] == [row["iou"] for row in narrow.values()]
    dense = [(x, y, x+4, y+8) for y in range(100, 260, 40) for x in range(100, 340, 8)]
    cross = iou(dense, [(x+8, y, r+8, b) for x, y, r, b in dense])
    assert cross["by_id"] == {"0": 120} and cross["iou"] == author["dense_union_iou"] == "29/31"
    return dict(widths=narrow, adjacent_words=cross)


def rejection(verify, altered):
    # Only an assertion in the validator is an observed rejection.
    try:
        verify(altered)
    except AssertionError as error:
        place = error.__traceback__
        while place.tb_next:
            place = place.tb_next
        assert place.tb_frame.f_code.co_name == "verify"
        return place.tb_lineno
    raise AssertionError("Unexpected acceptance")


def negative_controls(doc, plan, previous):
    verify = runpy.run_path(str(doc / CHECK))["verify"]
    assert verify(plan)["unique"] == 75
    original = (doc / BUILD).read_text()
    replays = {}
    for label, probe in previous["mutations"].items():
        old, new = probe["replace"]
        assert original.count(old) == 1
        with TemporaryDirectory() as work:
            copy = Path(work) / "docs"
            copy.mkdir()
            (copy / BUILD).write_text(original.replace(old, new))
            for args in ([], ["--check"]):
                subprocess.run([sys.executable, "-B", BUILD, *args], cwd=copy, stdout=subprocess.PIPE, check=True)
            altered = json.loads((copy / PLAN).read_text())
        example, = [c for c in altered["primary"] if c["id"] == probe["id"]]
        assert example["probe_box_px"] == probe["probe"]
        assert altered["base_words"]["step"] == probe["grid_step"]
        replays[label] = dict(id=probe["id"], replace=[old, new], first=example["probe_box_px"],
                              rejected_line=rejection(verify, altered))
    assert len(replays) == 4
    cases = {c["id"]: c for c in plan["primary"] + plan["supplementary"]}
    fresh = []

    def reject(key, kind, **updates):
        edited = deepcopy(plan)
        c, = [v for v in edited["primary"] + edited["supplementary"] if v["id"] == key]
        assert any(c[k] != v for k, v in updates.items())
        c.update(updates)
        fresh.append(dict(id=key, probe=kind, patch=updates, rejected_line=rejection(verify, edited)))

    for col in range(5):
        at_limit = f"074.{col+1:02d}--2"
        reject(f"074.{col+6:02d}", "truncate_size", xml_page_pt=cases[at_limit]["xml_page_pt"],
               expected_size_ok=True, expected_layer=True, mask_iou="1", expected_mask_pass=True)
        reject(f"074.{col+11}--1.9", "restore_duplicate", probe_box_px=cases[f"074.{col+16}"]["probe_box_px"],
               expected_word_bounds_ok=False, expected_layer=False)
        end = f"074.{col+21}"
        reject(end, "clip_end", probe_box_px=cases[end+"-2"]["probe_box_px"],
               expected_word_bounds_ok=True, expected_layer=True)
        start = f"074.{col+26}"
        for key, other in ((start, start+"--8"), (start+"--8", start)):
            reject(key, "opposite_direction", probe_box_px=cases[other]["probe_box_px"])
            reject(key, "accept_disjoint_masks", expected_mask_pass=True)
    for key in ("074.05", "074.05--2"):
        reject(key, "norm_instead_of_axes", expected_size_ok=False, expected_layer=False,
               mask_iou=None, expected_mask_pass=None)
    assert len(fresh) == 37
    return dict(rebuilt=replays, individual=fresh, rejected_by_kind=dict(Counter(row["probe"] for row in fresh)))


def main():
    with tarfile.open(pinned("astra", PREVIOUS)) as prior:
        old = json.load(prior.extractfile("./docs/" + PLAN))
        previous = json.load(prior.extractfile("./audit.json"))
    with TemporaryDirectory() as temp:
        root = Path(temp)
        doc = root / "docs"
        archive = unpack(root)
        plan = json.loads((doc / PLAN).read_text())
        author = json.loads((doc / "evidence/practicum-074-plan-fix/fix.json").read_text())
        data = verify_plan(doc, plan, old)
        assert author["unique"] == author["cards"] == data["unique"]
        data.update(archive=archive, original_review_sha256=PREVIOUS, short=verify_short(doc, author),
                    controls=boundary_scores(grid(plan["base_words"]), author),
                    negative=negative_controls(doc, plan, previous), verdict="ACCEPT", scope="static_plan_only")
        print(json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    main()
