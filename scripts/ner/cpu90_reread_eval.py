"""Select OCR lines for re-reading without using reference boxes or transcriptions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import re
from pathlib import Path
from time import perf_counter

import torch

import cpu90_audit as audit
import cpu90_images as images
import cpu90_reread as lines
import cpu90_runtime as runtime
import v3_ocr


DIGITS = re.compile(r"(?<!\w)(?:[0-9OoОоЗзIіl][ \t]?){5,31}[0-9OoОоЗзIіl](?!\w)")
AS_NUMBER = str.maketrans("OoОоЗзIіl", "000033111")
NUMBER_KEY = re.compile(r"\b(?:инн|огрн|снилс|сч[её]т|бик|паспорт|номер|индекс|account|postcode|pan|card)\b", re.I)


def repair(text):
    def fix(hit):
        s = hit[0]
        if (s.translate(AS_NUMBER) != s and sum(c.isdigit() for c in s) >= 5
                and NUMBER_KEY.search(text[max(0, hit.start()-48):hit.start()])):
            return s.translate(AS_NUMBER)
        return s
    return DIGITS.sub(fix, text)


def read(item):
    path, ocr = item
    text, boxes = ocr["text"], ocr["boxes"]
    start = perf_counter()
    new, rects, tries, accepted = lines.reread(path.read_bytes(), text, boxes)
    return new, rects, tries, accepted, perf_counter()-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    detector = runtime.Detector()
    pairs = images.read_pages(args.cache)
    inputs = [(args.input / f"seen-{j:04d}.png", c["arms"]["rus+eng"]) for j, (_, c) in enumerate(pairs)]
    start = perf_counter()
    with ThreadPoolExecutor(runtime.available_cpus()) as pool:
        replay = list(pool.map(read, inputs))
    elapsed = perf_counter()-start
    stats = Counter()
    arms = {k: images.Scores() for k in ("plain", "digits", "reread", "both")}
    for (_, cached), (_, ocr), (new, coords, tries, accept, cost) in zip(pairs, inputs, replay):
        old = ocr["text"]
        stats.update(lines=len(old.splitlines()), attempted=tries, accepted=accept, pages=int(tries>0),
                     seconds_sum=cost, digit_pages=int(repair(old) != old))
        for mode, meter in arms.items():
            text, boxes = (new, coords) if mode in ("reread", "both") else (old, ocr["boxes"])
            if mode in ("digits", "both"):
                text = repair(text)
            if len(text) != len(boxes):
                raise ValueError("Glyph mismatch")
            # Reproduce the 03 text stage independently of the current production version.
            with torch.inference_mode():
                base = runtime.cpu90_precision.predict(text, detector.engine, detector.verifier,
                                                       detector.categories)
                pred = runtime.cpu90_prose.extend(text, runtime.publish(text, base))
            meter.add(cached["gold_lines"], list(images.by_line(text, boxes, pred)), v3_ocr._iou)
    reports = {k: v.report(True) for k, v in arms.items()}
    for key, r in reports.items():
        print(key, r["Q_active"], r["micro"], r["empty_fp"])
    print(stats, elapsed)
    audit.save(args.out, {"results": reports, "counts": stats, "pages": len(inputs),
                          "reread_wall_s": elapsed, "workers": runtime.available_cpus()})


if __name__ == "__main__":
    main()
