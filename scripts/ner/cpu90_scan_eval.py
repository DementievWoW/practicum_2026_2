"""CPU ablation for OCR-specific corrections on previously disclosed raster controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
from statistics import median
from tempfile import TemporaryDirectory

from PIL import Image
import torch

import cpu90_audit as audit
import cpu90_glyphs as glyphs
import cpu90_images as scores
import cpu90_multiformat as bench
import cpu90_runtime as runtime
import scraber80
import v3_ocr


def envelope(boxes):
    """Ignore extreme vertical excursions of isolated OCR character boxes."""
    bounds = v3_ocr._envelope(boxes)
    if not bounds or len(boxes) < 7:
        return bounds
    glyphs = [b for b in boxes if b]
    if len(glyphs) < 7:
        return bounds
    height = median(b[3]-b[1] for b in glyphs)
    x, y, right, bottom = bounds
    if height < 4 or bottom-y < 1.8*height or right-x < 3*height:
        return bounds
    regular = [b for b in glyphs if b[3]-b[1] < 1.8*height]
    if len(regular)*4 >= len(glyphs)*3:
        top, base = min(b[1] for b in regular), max(b[3] for b in regular)
        if base-top <= 1.45*height:
            return x, top, right, base
    return bounds


def read(path):
    pdf = path.suffix == ".pdf"
    raw = subprocess.check_output(["pdftoppm", "-r", "150", "-singlefile", "-png", str(path)]) if pdf else path.read_bytes()
    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
    if pdf and (min(w, h) >= 800 or runtime.cpu90_pages.text_layer(path, "1", w, h, raw)):
        raise ValueError("This experiment expects small synthetic raster PDFs")
    t, boxes = runtime.cpu90_orientation.read(raw, w, h, False)
    base = {(a, b, d["type"]) for a, b, d in detector.spans(t, document_page=pdf)}
    full = glyphs.extend(t, base)

    def convert(spans, clip=True):
        projected = runtime.project([(a, b, {"type": k}) for a, b, k in sorted(spans)],
                                    t, boxes, w, h, envelope=envelope if clip else v3_ocr._envelope)
        return [(e["type"], e["bbox"]) for e in projected]

    return path.stem, {"base": convert(base, False), "no_geometry": convert(full, False),
                       "only_geometry": convert(base), "full": convert(full),
                       **{"without_"+k: convert(glyphs.extend(t, base, skip=k)) for k in glyphs.GROUPS}}


def evaluate(source):
    rows = list(bench.diversity.read(source))
    with TemporaryDirectory() as folder:
        root = Path(folder)
        _, pages, _, _, meta = bench.prepare(root, rows)
        meters = {}
        with ProcessPoolExecutor(max_workers=min(len(rows), runtime.available_cpus()),
                                 mp_context=mp.get_context("fork")) as workers:
            for uid, variants in workers.map(read, sorted((root / "input/images").iterdir())):
                gold = [(e["type"], e["bbox"]) for e in pages[uid, 0]["entities"]]
                for k, spans in variants.items():
                    meters.setdefault(k, scores.Scores()).add(gold, spans, scores.geo._iou)
    return {"inputs": meta, "dataset_sha256": scraber80.file_hash(source),
            "variants": {k: v.report() for k, v in meters.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.environ["OMP_THREAD_LIMIT"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    digest = scraber80.file_hash(Path(glyphs.__file__))
    detector = runtime.Detector()
    reports = {}
    for folder, name in (("cpu90-15", "cross"), ("cpu90-12", "balanced")):
        report = evaluate(audit.BASE / folder / (name+".jsonl"))
        reports[name] = report
        print(name, [(k, round(v["Q_active"], 5), v["empty_fp"], v["micro"]["matched"])
                     for k, v in report["variants"].items()], flush=True)
    if digest != scraber80.file_hash(Path(glyphs.__file__)):
        raise RuntimeError("OCR source changed during experiment")
    audit.save(args.out, {"sha256": digest, "results": reports})
