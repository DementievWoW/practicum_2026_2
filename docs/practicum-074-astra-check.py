"""Independent CPU review of synthetic 074 XML and masks.

python3 -B docs/practicum-074-astra-check.py NEW_OUTPUT [INPUT_ARCHIVE_DIR]
Use --replay to also run the two archived regression scripts once.
"""
import argparse
import ast
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import io
from itertools import chain
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

from PIL import Image

ARCHIVES = {
    "074": ("cpu90-luna-074.tar.gz", "a3c080a3d55d9925985afb9c98e000b7cd31448a532d54b2cb3fdb273708bb84"),
    "plan": ("cpu90-astra-074-plan-fix-independent-review.tar.gz",
             "85b858dd97a6a64db87ac4c35cc557eaa9283ec67da07dbb26ff9b9c82df867a"),
    "073": ("cpu90-luna-073-fix.tar.gz", "941f6d22f48a480a8308166b180ec0b847e546f33c1c390a10967c018bea4cb5"),
}
KEYS = ("xMin", "yMin", "xMax", "yMax")
BASE = [(x, y, x+4, y+8) for y in range(100, 260, 40) for x in range(100, 1000, 30)]


def digest(raw):
    return sha256(raw).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")


def hashes(root):
    return {str(p.relative_to(root)): digest(p.read_bytes()) for p in root.rglob("*") if p.is_file()}


def unpack(inputs, work):
    counts = {}
    for key, (name, pin) in ARCHIVES.items():
        src, dest = inputs/name, work/key
        assert digest(src.read_bytes()) == pin, name
        with tarfile.open(src) as f:
            assert all(m.isfile() or m.isdir() for m in f) and len(f.getnames()) == len(set(f.getnames()))
            f.extractall(dest, filter="data")
        mf = "docs/practicum-073-fix.sha256" if key == "073" else "SHA256SUMS"
        lines = (dest/mf).read_text().splitlines()
        expected = {str(Path(p)): h for h, p in (line.split("  ", 1) for line in lines)}
        actual = hashes(dest)
        stamp = actual.pop(mf)
        assert len(expected) == len(lines) and actual == expected
        counts[key] = dict(files=len(lines), sha256=pin, manifest=stamp)
    for file in ("docs/practicum-074-plan.sha256", "docs/practicum-074-plan-fix.sha256"):
        assert (work/"074"/file).read_bytes() == (work/"plan"/file).read_bytes()
        for line in (work/"plan"/file).read_text().splitlines():
            pin, path = line.split("  ", 1)
            assert digest((work/"074"/path).read_bytes()) == pin
    for name in ("scripts/ner/cpu90_pages.py", "docs/practicum-073-plan-fix.json",
                 *(f"docs/evidence/practicum-073-fix/{e}/073.{n}.{e}" for n in (11, 16) for e in ("xml", "png"))):
        assert (work/"073"/name).read_bytes() == (work/"074"/name).read_bytes()
    return counts


def function(path, name, ns, cls=None):
    nodes = ast.parse(path.read_text()).body
    if cls:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def router(ner, pages):
    """Run the pinned routing and projection functions only. No detector/reader import."""
    envelope = function(ner/"v3_ocr.py", "_envelope", {})
    project = function(ner/"cpu90_runtime.py", "project", dict(chain=chain, v3_ocr=SimpleNamespace(_envelope=envelope)))
    ns = dict(Image=Image, io=io, project=project, cpu90_pages=pages)
    image = function(ner/"cpu90_runtime.py", "image", ns, "Detector")

    def call(xml, raster, size):
        events, values, hist = [], [], []
        layers = []
        parse, histogram = pages.parse_layer, Image.Image.histogram

        def transport(cmd, **kwargs):
            assert cmd[0] in ("pdftoppm", "pdftotext") and cmd[cmd.index("-r")+1] == "150"
            events.append(cmd[0])
            return SimpleNamespace(returncode=0, stdout=raster if cmd[0] == "pdftoppm" else xml)

        def read(raw, w, h, scan):
            assert (raw, w, h) == (raster, *size) and scan == (min(size) >= 800)
            events.append("stub_scan" if scan else "stub_small")
            return "", []

        def spans(text, document_page, ocr):
            assert document_page and ocr == (layers[0] is None)
            return [(m.start(), m.end(), {"word": i}) for i, m in enumerate(re.finditer(r"\S+", text))]

        def capture_float(raw):
            values.append(float(raw))
            return values[-1]

        def capture_hist(im, *args, **kwargs):
            h = histogram(im, *args, **kwargs)
            hist.append(sum(h[:150]))
            return h

        def observe(*args):
            assert args == (xml, *size, raster)
            events.append("parse_layer")
            layers.append(parse(*args))
            return layers[-1]

        ns["subprocess"] = SimpleNamespace(run=transport, PIPE=None)
        ns["cpu90_orientation"] = SimpleNamespace(read=read)
        with (patch.object(pages, "subprocess", ns["subprocess"]),
              patch.object(pages, "float", capture_float, create=True),
              patch.object(pages, "parse_layer", observe),
              patch.object(pages, "covers_ink", wraps=pages.covers_ink) as ink,
              patch.object(Image.Image, "histogram", capture_hist)):
            result = image(SimpleNamespace(spans=spans), Path("synthetic.pdf"), 0)
        assert events[:3] == ["pdftoppm", "pdftotext", "parse_layer"] and len(layers) == 1
        assert len(events) == 3 + int(layers[0] is None)
        entities = result["entities"]
        assert [x["word"] for x in entities] == list(range(len(entities)))
        return layers[0], [x["bbox"] for x in entities], values, dict(
            ink_calls=ink.call_count, histogram=hist, fallback=events[3:])

    return call


def decode(xml):
    page, = ET.fromstring(xml).iterfind(".//{*}page")
    lines = list(page.iterfind(".//{*}line"))
    rects, words = [], []
    for line in lines:
        tokens = []
        for word in line.iterfind("{*}word"):
            rects.append(tuple(F(word.get(k)) for k in KEYS))
            tokens.append(word.text)
        words.append(tokens)
    return tuple(F(page.get(k)) for k in ("width", "height")), rects, words


def replace_boxes(raw, rects):
    root = ET.fromstring(raw)
    for node, box in zip(root.iterfind(".//{*}word"), rects, strict=True):
        for key, value in zip(KEYS, box, strict=True):
            assert int(value) == value
            node.set(key, str(int(value)))
    return ET.tostring(root, encoding="utf-8")


def cells(rect):
    x, y, r, b = map(int, rect)
    assert tuple(rect) == (x, y, r, b)
    return {(i, j) for j in range(y, b) for i in range(x, r)}


def points(rects):
    return set().union(*(cells(box) for box in rects))


def foreground(raw, size):
    with Image.open(io.BytesIO(raw)) as im:
        assert im.size == size and im.mode == "1"
        flat = im.convert("L").tobytes()
    return {(m.start() % size[0], m.start() // size[0]) for m in re.finditer(rb"\xff", flat)}


def overlap(a, b):
    common, total = len(a & b), len(a | b)
    return dict(intersection=common, union=total, iou=str(F(common, total)))


def probe_mask(source, projected):
    by_id = [overlap(cells(a), cells(b))["iou"] for a, b in zip(BASE, projected, strict=True)]
    score = overlap(source, points(projected))
    return dict(by_id=dict(Counter(by_id)), combined=score, passes=2*score["intersection"] >= score["union"])


def expected_positions(rects):
    """Single-letter tokens; keep the separators in the character map."""
    expected = []
    for x, y, r, b in rects:
        if expected:
            expected.append(None)
        expected.append((math.floor(x), math.floor(y), math.ceil(r), math.ceil(b)))
    return expected


def check_long(data, cards, author, call, out):
    sources, evidence, pairs, statuses, mutations, fingerprints = {}, {}, {}, {}, {}, set()
    all_coords = {}
    for group in ("primary", "supplementary"):
        statuses[group] = Counter()
        for card in cards[group]:
            key, style = card["id"], card["style"]
            ref, size = author[key], tuple(card["raster_px"])
            xml = (data/f"xml/{key}.xml").read_bytes()
            pt, rects, lines = decode(xml)
            assert lines == [["I"]*30]*4 and len(rects) == 120
            assert digest(xml) == ref["xml_sha256"]
            assert pt == tuple(map(F, card["xml_page_pt"]))
            assert rects[0] == tuple(map(F, card["probe_box_px"])) == tuple(map(F, ref["first"]))
            shift = card["row"] == 6
            if shift:
                dx, dy = (F(card["delta_px"]) if k in card["axes"] else 0 for k in "xy")
                assert rects == [(x+dx, y+dy, r+dx, b+dy) for x, y, r, b in BASE]
            else:
                assert rects[1:] == BASE[1:]
            fingerprints.add((size, pt, tuple(rects)))
            if style not in sources:
                raw = (data/f"masks/source-{style}.png").read_bytes()
                pixels = foreground(raw, size)
                assert pixels == points(BASE) and len(pixels) == 3840
                sources[style] = raw, pixels
            raw, pixels = sources[style]
            assert digest(raw) == ref["source_sha256"]
            layer, projected, reads, trace = call(xml, raw, size)
            offsets = [v*150/72-n for v, n in zip(pt, size, strict=True)]
            approx = [float(v)*150/72-n for v, n in zip(pt, size, strict=True)]
            size_ok = max(map(abs, offsets)) <= 2
            assert size_ok == (max(map(abs, approx)) <= 2) == card["expected_size_ok"] == ref["size_ok"]
            assert list(map(abs, approx)) == ref["page_error_abs_px"]
            valid = all(-2 <= b[j] < b[j+2] <= size[j]+2 for b in rects for j in (0, 1))
            assert valid == card["expected_word_bounds_ok"] == ref["word_bounds"]
            keep = size_ok and valid
            assert keep == card["expected_layer"] == ref["accepted"] == (layer is not None)
            # Width comparison can short-circuit height. No word reads on a size failure.
            n = 1 if abs(offsets[0]) > 2 else 2
            parsed_words = (len(reads)-n)//4
            assert parsed_words == (0 if not size_ok else 120 if valid else 1)
            assert reads == list(map(float, (*pt[:n], *chain.from_iterable(rects[:parsed_words]))))
            assert bool(parsed_words) == ref["bounds_checked_by_parser"]
            assert trace["ink_calls"] == ref["ink_calls"] == 0
            assert trace["fallback"] == ([] if keep else ["stub_scan"])
            reason = "accepted" if keep else "word_bounds" if size_ok else "page_size"
            statuses[group][reason] += 1
            boxes = []
            if keep:
                text, positions = layer
                assert text == "\n".join(" ".join(line) for line in lines)
                assert positions == expected_positions(rects)
                boxes = positions[::2]
                assert projected == [[max(0, x), max(0, y), min(size[0], r), min(size[1], b)] for x, y, r, b in boxes]
            else:
                assert not projected
            evidence[key] = dict(group=group, decision=reason, route=trace, xml=digest(xml), page_error_px=approx,
                                 exact_error_px=list(map(str, offsets)), page_axes_read=n, parsed_words=parsed_words,
                                 before_clip=boxes[:1], projected=projected[:1])
            all_coords[key] = dict(raw=[list(map(str, q)) for q in rects], parser=boxes, projection=projected)
            if card["mask_iou"] is not None:
                observed = probe_mask(pixels, projected)
                assert observed["combined"] == ref["mask"]
                assert observed["passes"] == card["expected_mask_pass"]
                assert observed["by_id"] == {card["mask_iou"]: 120}
            else:
                assert "mask" not in ref
            if shift:
                png = (data/f"masks/{key}.png").read_bytes()
                assert foreground(png, size) == points(projected) == points(rects)
                assert ref["paired_zero"] == 120 and not observed["passes"]
                # Construct and parse a real stationary companion with identical page dimensions.
                stationary = replace_boxes(xml, BASE)
                assert decode(stationary) == (pt, BASE, lines)
                actual, fixed, fixed_reads, tag = call(stationary, raw, size)
                assert actual == (text, expected_positions(BASE)) and fixed == list(map(list, BASE))
                assert len(fixed_reads) == 482 and not tag["fallback"] and not tag["ink_calls"]
                control = probe_mask(pixels, fixed)
                assert control["combined"] == ref["stationary_control"] and control["by_id"] == {"1": 120}
                (out/f"stationary/{key}.xml").write_bytes(stationary)
                pairs[key] = dict(shift=[int(dx), int(dy)], source_sha256=digest(raw),
                                  shifted_xml=digest(xml), target_png=digest(png), shifted=observed,
                                  control_xml=digest(stationary), control=control, control_trace=tag)
            # Evaluate the six alternatives from the actual XML, before rounding.
            tests = {
                "truncate": all(int(abs(e)) <= 2 for e in offsets) and valid,
                "start_only": size_ok and all(-2 <= b[j] <= size[j]+2 for b in rects for j in (0, 1)),
                "norm": sum(e*e for e in offsets) <= 4 and valid,
                "double_scale": all(abs(p*F(25, 12)**2-s) <= 2 for p, s in zip(pt, size)) and valid,
                "clip": size_ok and all(max(0, b[j]) < min(size[j], b[j+2]) for b in rects for j in (0, 1)),
            }
            for name, alt in tests.items():
                if alt != keep:
                    mutations.setdefault(name, []).append(key)
            if shift and not observed["passes"]:
                mutations.setdefault("mask_accept", []).append(key)
    assert len(evidence) == len(fingerprints) == 75 and len(pairs) == 10
    assert len({c["xml"] for c in evidence.values()}) == 75
    assert mutations == author["negative"]
    assert {f.stem for f in (data/"xml").iterdir()} == set(evidence)
    assert {f.stem for f in (data/"masks").iterdir()} == set(pairs) | {"source-"+s for s in sources}
    save(out/"cards.json", evidence)
    save(out/"pairs.json", pairs)
    save(out/"alternatives.json", mutations)
    (out/"coordinates.json").write_text(json.dumps(all_coords, sort_keys=True, separators=(",", ":"))+"\n")
    return dict(decisions=statuses, unique=len(fingerprints), shift_pairs=len(pairs),
                projected_words=sum(len(v["projection"]) for v in all_coords.values()),
                negative={k: len(v) for k, v in mutations.items()})


def check_short(folder, results, call):
    records = {}
    for key in ("073.11", "073.16"):
        raw = (folder/f"png/{key}.png").read_bytes()
        original = (folder/f"xml/{key}.xml").read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            ink = {(m.start() % w, m.start() // w) for m in re.finditer(rb"[\x00-\x95]", im.tobytes())}
        assert len(ink) == 10000 and (w, h) == (1800, 600)
        pt, boxes, lines = decode(original)
        assert lines == [["Alpha"], ["Beta"]] and pt == (864, 288)
        for dx in (0, 8):
            moved = [(int(x)+dx, int(y), int(r)+dx, int(b)) for x, y, r, b in boxes]
            xml = replace_boxes(original, moved) if dx else original
            zones = [(x-2, y-2, r+3, b+3) for x, y, r, b in moved]
            remaining = len(ink - points(zones))
            layer, output, _, trace = call(xml, raw, (w, h))
            assert trace["ink_calls"] == 1 and trace["histogram"] == [len(ink), remaining]
            keep = 100*remaining <= 3*len(ink)
            assert (layer is not None) == keep and trace["fallback"] == ([] if keep else ["stub_small"])
            assert output == (list(map(list, moved)) if keep else [])
            assert results[key][str(dx)] == dict(accepted=keep, ink_calls=1, total=len(ink), residual=remaining)
            records[f"{key}+{dx}"] = dict(shift=[dx, 0], layer=keep, trace=trace, words=moved, zones=zones,
                                          residual=remaining, raster=digest(raw), projection=output)
    return records


def sensitivity(exp, data, work):
    """Intervene on one output at a time in memory, then compare every saved file."""
    pages = exp.pages
    parse, cover, score = pages.parse_layer, pages.covers_ink, exp.score
    by_xml = {digest(p.read_bytes()): p.stem for p in (data/"xml").glob("*.xml")}
    pixels = foreground((data/"masks/source-A.png").read_bytes(), (1800, 1200))
    short_png = (data.parent/"practicum-073-fix/png/073.11.png").read_bytes()
    original = hashes(data)
    runs = {}
    for mode in ("baseline", "074.01", "074.11", "074.26", "073.11"):
        ids, calls, changes = [], {}, []
        dest = work/("probe-"+mode)

        def watch_parse(xml, *args):
            key = by_xml.get(digest(xml), "short")
            ids.append(key)
            output = parse(xml, *args)
            if key != mode:
                return output
            text, positions = output
            revised = list(positions)
            index = 0
            if key == "074.01":
                index = len(positions)-1
                x, y, r, b = positions[index]
                revised[index] = (x+1, y, r+1, b)
            elif key == "074.11":
                assert positions[0][0] == -2
                revised[0] = (0, *positions[0][1:])
            elif key == "074.26":
                for i, rect in enumerate(positions):
                    if rect is not None:
                        x, y, r, b = rect
                        revised[i] = (x-8, y, r-8, b)
            changed = sum(a != b for a, b in zip(positions, revised, strict=True))
            example = dict(id=key, word_index=index//2, before=positions[index], after=revised[index], altered=changed)
            if key == "074.26":
                example.update(original_mask=probe_mask(pixels, positions[::2]), altered_mask=probe_mask(pixels, revised[::2]))
                assert example["altered_mask"]["passes"] and changed == 120
            else:
                assert changed == 1
            changes.append(example)
            return text, revised

        def watch_score(left, right):
            calls.setdefault(ids[-1], []).append("self" if left is right else "two_images")
            return score(left, right)

        def watch_cover(raw, rects):
            if mode != "073.11" or raw != short_png or rects[0][0] != 68:
                return cover(raw, rects)
            # Keep only the first word shifted. Record the production histogram, not a reconstruction.
            x, y, r, b = rects[1]
            one_only = [rects[0], (x-8, y, r-8, b)]
            hist = []
            original_histogram = Image.Image.histogram

            def observe(im, *args, **kwargs):
                counts = original_histogram(im, *args, **kwargs)
                hist.append(sum(counts[:150]))
                return counts

            with patch.object(Image.Image, "histogram", observe):
                accepted = cover(raw, one_only)
            assert hist == [10000, 324] and not accepted
            changes.append(dict(id=mode, before=rects, after=one_only, measured_histogram=hist, accepted=accepted))
            return accepted

        with (patch.object(pages, "parse_layer", watch_parse), patch.object(pages, "covers_ink", watch_cover),
              patch.object(exp, "score", watch_score), patch.object(subprocess, "run", side_effect=AssertionError("unexpected tool"))):
            exp.run(dest)
        assert len(changes) == int(mode != "baseline")
        generated = hashes(dest)
        assert generated == original and len(generated) == 91
        assert all((dest/k).read_bytes() == (data/k).read_bytes() for k in original)
        rec = dict(identical_files=len(generated), changes=changes, results_sha256=generated["results.json"])
        if mode == "baseline":
            shifts = sorted(k for k in calls if len(calls[k]) == 2)
            assert len(shifts) == 10 and all(calls[k] == ["two_images", "self"] for k in shifts)
            assert Counter(ids) == Counter([*by_xml.values(), *(["short"]*4)])
            rec.update(long_calls=len(ids)-4, short_calls=4, score_inputs=calls, stationary_xml_calls=0)
        if mode == "073.11":
            rec["recorded_residual"] = json.loads((dest/"results.json").read_bytes())["short"]["073.11"]["8"]["residual"]
            assert rec["recorded_residual"] == 348
        runs[mode] = rec
    return runs


def main():
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", nargs="?", type=Path, default=Path.home()/".local/state")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"stationary").mkdir()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        counts = unpack(args.inputs, work)
        if args.replay:
            for stage, script in (("074", "cpu90_074"), ("073", "cpu90_073_fix")):
                subprocess.run(["bash", f"scripts/ner/{script}/repeat.sh"], cwd=work/stage, check=True)
        current, previous = work/"074", work/"073"
        data = current/"docs/evidence/practicum-074"
        plan = json.loads((current/"docs/practicum-074-plan.json").read_bytes())
        author = json.loads((data/"results.json").read_bytes())
        ner = current/"scripts/ner"
        sys.path[:0] = [str(ner/"cpu90_074"), str(ner)]
        import experiment
        assert Path(experiment.__file__) == ner/"cpu90_074/experiment.py"
        assert Path(experiment.pages.__file__) == ner/"cpu90_pages.py"
        call = router(previous/"scripts/ner", experiment.pages)
        summary = check_long(data, plan, author, call, args.out)
        short = check_short(data.parent/"practicum-073-fix", author["short"], call)
        probes = sensitivity(experiment, data, work)
        save(args.out/"short.json", short)
        save(args.out/"sensitivity.json", probes)
        summary.update(inputs=counts, verdict="REPAIR", retained_outputs=len(probes)-1,
                       fallback_long=sum(v["page_size"]+v["word_bounds"] for v in summary["decisions"].values()),
                       fallback_short=sum(bool(v["trace"]["fallback"]) for v in short.values()))
        save(args.out/"summary.json", summary)


if __name__ == "__main__":
    main()
