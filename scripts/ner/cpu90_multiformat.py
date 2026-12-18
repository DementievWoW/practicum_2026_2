"""One independently styled raster per source document. Offline research only."""
import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cpu90_audit as audit
import cpu90_diversity as diversity
import cpu90_fresh
import cpu90_layout
import cpu90_public as public
import cpu90_resample as samples
import cpu90_reserve_eval as evaluation
import cpu90_text as texts
import scraber80
import v3_ocr as boxes


SEED = 618
FORMATS = ("png", "jpg", "pdf")
FONTS = ("DejaVuSans", "DejaVuSerif", "DejaVuSansMono")
SIZES = (18, 24, 30)
EPOCH = time.gmtime(0)


def assignment(n):
    styles = list(product(FORMATS, FONTS, SIZES))
    result = (styles * ((n + len(styles)-1)//len(styles)))[:n]
    random.Random(SEED).shuffle(result)
    return result


@lru_cache(maxsize=None)
def font_for(name, size):
    return ImageFont.truetype(name+".ttf", size, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=16384)
def glyph(name, size, char):
    font = font_for(name, size)
    mask, (dx, dy) = font.getmask2(char, mode="L")
    bounds = mask.getbbox()
    return round(font.getlength(char)), (tuple(v+d for v,d in zip(bounds, (dx,dy,dx,dy)))
                                         if bounds else None)


def draw(row, name, size):
    """Draw all characters without using annotations for positioning or line breaks."""
    font = font_for(name, size)
    text = row["text"]
    step = sum(font.getmetrics()) + 8
    margin = 35
    x, y = margin, margin
    layout, rects = [], []
    for c in text:
        if c == "\n":
            x, y = margin, y + step
            rects.append(None)
            continue
        if not c.isprintable() and not c.isspace():
            raise ValueError("Unexpected control code")
        advance, bounds = glyph(name, size, c)
        if bounds:
            layout.append((x, y, c))
        rects.append(tuple(v+d for v,d in zip(bounds, (x,y,x,y))) if bounds else None)
        x += advance

    def dimension(pixels):
        # A multiple of 25 px is an integer number of points at 150 DPI.
        return 25 * ((pixels + 24)//25)
    w = dimension(max((b[2] for b in rects if b), default=margin)+margin)
    h = dimension(y+step+margin)
    image = Image.new("L", (w,h), 255)
    pen = ImageDraw.Draw(image)
    for x,y,c in layout:
        pen.text((x,y), c, font=font, fill=0)
    gold = []
    for entity in row["entities"]:
        a,b = entity["start"], entity["end"]
        if "\n" in text[a:b] or text[a:b].strip() != text[a:b]:
            raise ValueError("An entity spans lines or includes edge whitespace")
        region = boxes._envelope(rects[a:b])
        if not region or not (0 <= region[0] < region[2] <= w and 0 <= region[1] < region[3] <= h):
            raise ValueError("Reference outside page")
        if image.crop(region).getextrema()[0] >= 128:
            raise ValueError("Reference does not contain ink")
        gold.append({"type": entity["type"], "bbox": list(region)})
    return image, gold


def render(job):
    path, row, (fmt, name, size) = job
    image, gold = draw(row, name, size)
    if fmt == "pdf":
        image.save(path, format="PDF", resolution=150.0, quality=86,
                   title="Scan", creationDate=EPOCH, modDate=EPOCH)
        decoded = cpu90_layout._render_pdf(path, 0).convert("L")
    elif fmt in ("jpg", "png"):
        image.save(path, dpi=(150,150), quality=62)
        with Image.open(path) as raw:
            decoded = raw.convert("L")
    else:
        raise ValueError("Unknown format")
    if image.size != decoded.size or any(
            decoded.crop(e["bbox"]).getextrema()[0] >= 128 for e in gold):
        raise ValueError("Invalid raster conversion")
    return image.size, {"entities": gold}, scraber80.file_hash(path)


def prepare(root, rows):
    folder = root/"input/images"
    folder.mkdir(parents=True)
    styles = assignment(len(rows))
    gold, pages, sizes, jobs, files = {}, {}, {}, [], hashlib.sha256()
    by_id = {}
    with (root/"input/text_input.jsonl").open("x", encoding="utf-8") as handle:
        for i, (row,style) in enumerate(zip(rows, styles, strict=True)):
            uid = f"doc-{i:05d}"
            gold[uid,None] = {**row,"id":uid}
            by_id[uid] = style
            handle.write(json.dumps({"id":uid, "text":row["text"]},ensure_ascii=False)+"\n")
            jobs.append((folder/(uid+"."+style[0]), row, style))
    with ProcessPoolExecutor(max_workers=min(len(jobs), len(os.sched_getaffinity(0)))) as pool:
        for uid,(size, page, digest) in zip(by_id, pool.map(render,jobs,chunksize=4), strict=True):
            pages[uid,0] = page
            sizes[uid] = size
            files.update(bytes.fromhex(digest))
    metadata = {"text_sha256":scraber80.file_hash(root/"input/text_input.jsonl"),
                "ordered_page_digests_sha256":files.hexdigest(), "style_seed": SEED,
                "styles": Counter(".".join(map(str,s)) for s in styles),
                "font_sha256": {name: scraber80.file_hash(Path(font_for(name,24).path)) for name in FONTS}}
    return gold, pages, sizes, by_id, metadata


def breakdown(pages, output, styles):
    result = {}
    for axis, key in enumerate(("format","font","pixels")):
        result[key] = {}
        for value in sorted({s[axis] for s in styles.values()}):
            subset = {k:v for k,v in pages.items() if styles[k[0]][axis] == value}
            score = public.evaluate(subset,{k:output[k] for k in subset},images=True)
            score.pop("per_class")
            result[key][str(value)] = {"pages":len(subset), **score}
    return result


def verify(dataset, manifest, coverage):
    meta = json.loads(manifest.read_text())
    report = json.loads(coverage.read_text())
    digest = scraber80.file_hash(dataset)
    if digest != meta["generated_jsonl_sha256"] or digest != report["extra_sha256"]:
        raise ValueError("Unverified gold JSONL")
    rows = list(diversity.read(dataset))
    check = report["datasets"]["diverse"]
    if len(rows) != len({r["id"] for r in rows}) or len(rows) != check["unique_texts"]:
        raise ValueError("Duplicate document")
    if any(v["rows_with_same_text"] for v in check["overlaps"].values()):
        raise ValueError("Overlap with train or controls")
    hashes = {scraber80.text_hash(r["text"]) for r in rows}
    previous = {"fresh":cpu90_fresh.generate(),
                "public":public.rows(public.PUBLIC/"input/text_input.jsonl").values()}
    previous.update({k:texts.rows_for(k) for k in texts.DATA})
    for key, data in previous.items():
        if any(scraber80.text_hash(r["text"]) in hashes for r in data):
            raise ValueError(f"Overlap with {key}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","manifest","coverage","out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline", default="practicum-cpu:cpu90-05b")
    parser.add_argument("--candidate", default="practicum-cpu:cpu90-06")
    parser.add_argument("--context", default="default")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    docker = ["docker","--context",args.context]
    image_ids = {name:subprocess.check_output([*docker,"image","inspect","--format","{{.Id}}",ref],
                                              text=True).strip()
                 for name,ref in [("baseline",args.baseline),("candidate",args.candidate)]}
    if len(set(image_ids.values())) != 2:
        raise ValueError("Expected distinct images")
    print("Frozen", image_ids, flush=True)
    rows = verify(args.dataset, args.manifest, args.coverage)
    reports, answers = {}, []
    with TemporaryDirectory() as work:
        root = Path(work)
        gold, pages, sizes, styles, metadata = prepare(root, rows)
        print("Verified", len(gold), "texts and", len(pages), "pages", flush=True)
        for arm, iid in image_ids.items():
            summary, output = evaluation.run(root,docker,iid,arm,gold,pages,sizes)
            summary["page_groups"] = breakdown(pages, output[1], styles)
            reports[arm] = summary
            answers.append(output)
    counts = evaluation.paired(gold,pages,answers)
    actual = samples.macro(samples.aggregate(counts,0).sum(axis=0))
    expected = [[v["text"]["Q_active"],v["image"]["Q_active"]] for v in reports.values()]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    stats = {name+suffix:evaluation.compare(counts,index,reports,link)
             for index,name in enumerate(("document","family"))
             for suffix,link in [("_linked",True),("_independent",False)]}
    print(stats["family_linked"])
    audit.save(args.out, {"source_sha256":scraber80.file_hash(Path(__file__)),
                          "manifest_sha256":scraber80.file_hash(args.manifest),
                          "dataset_sha256":scraber80.file_hash(args.dataset),
                          "coverage_sha256":scraber80.file_hash(args.coverage),
                          "inputs":metadata, "arms":reports, "resampling":stats,
                          "iterations":samples.ITERATIONS, "seed":samples.SEED})


if __name__ == "__main__":
    main()
