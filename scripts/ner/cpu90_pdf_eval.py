"""Ablate PDF layout, context and geometry on the two local public pages."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import subprocess

from PIL import Image
import torch

import cpu90_audit as audit
import cpu90_images as scores
import cpu90_pages as pages
import cpu90_precision as precision
import cpu90_public as public
import cpu90_runtime as runtime
import v3_ocr as boxes


def read(pair):
    path, mode = pair
    raw = subprocess.check_output(["pdftoppm", "-r", "150", "-singlefile", "-png", str(path)])
    with Image.open(io.BytesIO(raw)) as im:
        size = im.size
    if mode == "layer":
        return path.stem, mode, size, pages.text_layer(path, "1", *size)
    markup = subprocess.run(["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", mode,
                             "-c", "hocr_char_boxes=1", "hocr"], input=raw,
                            capture_output=True, check=True).stdout
    return path.stem, mode, size, boxes._parse_hocr(markup.decode())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    detector = runtime.Detector()
    truth = public.rows(public.PUBLIC/"labels/imgs_labels.jsonl")
    tests = [(path, mode) for path in sorted((public.PUBLIC/"input/imgs").glob("*.pdf"))
             for mode in ("6", "3", "layer")]
    results = defaultdict(scores.Scores)
    with ThreadPoolExecutor(len(tests)) as pool:
        data = {(name, mode): (size, result) for name, mode, size, result in pool.map(read, tests)}
    for (name, _), row in truth.items():
        gold = [(e["type"], e["bbox"]) for e in row["entities"]]
        for mode in ("6", "3", "layer"):
            size, layer = data[name, mode]
            use_ocr = layer is None or mode != "layer"
            text, glyphs = layer or data[name, "3"][1]
            base = precision.predict(text, detector.engine, detector.verifier, detector.categories)
            orig = runtime.publish(text, base)
            for tag, spans in (("normal", orig), ("context", pages.extend(text, orig))):
                for margin in (0, .125, .20):
                    pred = []
                    for label, (x, y, r, b) in scores.by_line(text, glyphs, spans):
                        dy = round((b-y) * margin) if use_ocr else 0
                        pred.append((label, (max(x, 0), max(0, y-dy), min(r,size[0]), min(size[1],b+dy))))
                    results[f"{mode}/{tag}/{margin}"].add(gold, pred, boxes._iou)
    report = {name: meter.report(True) for name, meter in results.items()}
    for key, result in report.items():
        print(key, round(result["Q_active"], 4), result["micro"]["matched"], result["micro"]["predicted"])
    audit.save(args.out, report)


if __name__ == "__main__":
    main()
