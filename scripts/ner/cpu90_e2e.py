"""Materialize only synthetic contest inputs, then score real JSONL outputs strictly."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import ImageFont

import cpu90_audit as audit
import cpu90_images as images
import cpu90_ocr as replay
import cpu90_runtime as runtime
import cpu90_shift as shift
import cpu90_text as texts
import roadmap_ocr as e7
import v3_ocr as geo


def render(folder, row, font, reference=None):
    path = folder / (row["id"] + ".png")
    glyphs = geo._render(row["text"], path, font)
    step = sum(font.getmetrics()) + 8
    spans = []
    for e in row["entities"]:
        lines = defaultdict(list)
        for box in glyphs[e["start"]:e["end"]]:
            if box:
                lines[(box[1] - 24) // step].append(box)
        spans.extend([e["type"], geo._envelope(line)] for line in lines.values())
    if reference:
        if reference["quality"] == "degraded":
            e7.degrade(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != reference["png_sha256"]:
            raise ValueError("Mismatch with E7 pixels")
    with geo.Image.open(path) as im:
        return {"boxes": spans, "size": list(im.size)}


def make(work):
    folder = work / "input/images"
    folder.mkdir(parents=True, exist_ok=False)
    gold = {"text": {}, "image": {}}
    with (work / "input/text_input.jsonl").open("x", encoding="utf-8") as out:
        for group, rows in [("seen", texts.rows_for("c200-blind")), ("shift", list(shift.generate()))]:
            for i, row in enumerate(rows):
                key = f"{group}-{i:04d}"
                out.write(json.dumps({"id": key, "text": row["text"]}, ensure_ascii=False) + "\n")
                gold["text"][key] = {
                    "length": len(row["text"]),
                    "spans": [[k, [a, b]] for a, b, k in sorted(audit.c200.gold(row, audit.LABELS))]}
    font = ImageFont.truetype("DejaVuSansMono.ttf", 32)
    for i, line in enumerate(replay.PAGES.read_text().splitlines()):
        page = json.loads(line)
        key = f"seen-{i:04d}"
        row = {"id": key, "text": page["gold_text"], "entities": [
            {"start": a, "end": b, "type": k} for a, b, k in page["gold"]]}
        gold["image"][key] = render(folder, row, font, page)
    font = ImageFont.truetype("DejaVuSansMono.ttf", 24)
    for i, row in enumerate(shift.generate()):
        key = f"shift-{i:04d}"
        gold["image"][key] = render(folder, {**row, "id": key}, font)
    audit.save(work / "gold.json", gold)
    print({k: len(v) for k, v in gold.items()})


def score(work, output, report):
    expected = json.loads((work / "gold.json").read_text())
    categories = runtime.categories()
    scores = defaultdict(images.Scores)
    counts, digest = {}, {}
    if {p.name for p in output.iterdir()} != {"text_pred.jsonl", "img_pred.jsonl"}:
        raise ValueError("Unexpected output files")
    for mode, name in (("text", "text_pred.jsonl"), ("image", "img_pred.jsonl")):
        path = output / name
        digest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        pending = expected[mode].copy()
        counts[mode] = len(pending)
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            doc = pending.pop(row["id"])
            group = row["id"].split("-")[0]
            pred = []
            if not isinstance(row["entities"], list):
                raise ValueError("Expected entities array")
            if mode == "image" and (type(row["page"]) is not int or row["page"] != 0):
                raise ValueError("Unexpected page for PNG")
            last = 0
            for ent in row["entities"]:
                kind = ent["type"]
                if ent["category"] != categories[kind] or not 0 <= ent["confidence"] <= 1:
                    raise ValueError("Invalid metadata")
                if mode == "text":
                    a, b = ent["start"], ent["end"]
                    if type(a) is not int or type(b) is not int or not last <= a < b <= doc["length"]:
                        raise ValueError("Invalid span")
                    last = b
                    pred.append((kind, [a, b]))
                else:
                    x, y, r, b = ent["bbox"]
                    if not (0 <= x < r <= doc["size"][0] and 0 <= y < b <= doc["size"][1]):
                        raise ValueError("Invalid box")
                    pred.append((kind, ent["bbox"]))
            if mode == "text":
                scores[group, mode].add(doc["spans"], pred, images.text_iou)
            else:
                scores[group, mode].add(doc["boxes"], pred, geo._iou)
        if pending:
            raise ValueError("Missing predictions")
    results = {}
    for group in ("seen", "shift"):
        t, i = (scores[group, mode].report(True) for mode in ("text", "image"))
        results[group] = {"text": t, "image": i,
                          "local_mix": .7 * t["Q_active"] + .3 * i["Q_active"]}
        print(group, t["Q_active"], i["Q_active"], results[group]["local_mix"])
    audit.save(report, {"datasets": results, "sha256": digest, "counts": counts,
                        "runtime_sha": hashlib.sha256(Path(runtime.__file__).read_bytes()).hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.score and args.report:
        score(args.work, args.score, args.report)
    elif not args.score and not args.report:
        make(args.work)
    else:
        parser.error("Pass --score and --report together")
