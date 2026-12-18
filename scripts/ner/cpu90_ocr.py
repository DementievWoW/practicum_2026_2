"""Regenerate the two-language Tesseract arms of the E7 CPU experiment."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from PIL import ImageFont

import roadmap_ocr as e7
import v3_ocr as geometry


PAGES = e7.OUT / "pages.jsonl"
LANGS = ("rus+eng", "eng+rus")


def recognize(engine, png, lang):
    start = perf_counter()
    result = subprocess.run(
        [engine, str(png), "stdout", "-l", lang, "--psm", "6",
         "-c", "hocr_char_boxes=1", "hocr"],
        check=True, capture_output=True, encoding="utf-8", timeout=60,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    text, boxes = geometry._parse_hocr(result.stdout)
    if not text.strip() or len(text) != len(boxes):
        raise ValueError(f"Unusable OCR output for {lang}")
    return {"text": text, "boxes": boxes, "ms": 1000 * (perf_counter() - start)}


def run_page(engine, page):
    with tempfile.TemporaryDirectory(prefix="cpu90-") as directory:
        png = Path(directory) / "page.png"
        font = ImageFont.truetype("DejaVuSansMono.ttf", 32)
        glyphs = geometry._render(page["gold_text"], png, font)
        # Reconstruct a separate reference box per printed line.
        gold_lines = []
        step = sum(font.getmetrics()) + 8
        for a, b, label in page["gold"]:
            by_line = {}
            for box in glyphs[a:b]:
                if box is not None:
                    by_line.setdefault((box[1] - 24) // step, []).append(box)
            gold_lines.extend((label, geometry._envelope(row)) for row in by_line.values())
        if page["quality"] == "degraded":
            e7.degrade(png)
        digest = hashlib.sha256(png.read_bytes()).hexdigest()
        if digest != page["png_sha256"]:
            raise ValueError("Regenerated page differs from E7")
        return {"id": page["id"], "quality": page["quality"], "png": digest,
                "gold_lines": gold_lines, "arms": {
                    lang: recognize(engine, png, lang) for lang in LANGS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()
    engine = shutil.which("tesseract")
    if not engine or not {"rus", "eng"} <= set(subprocess.check_output(
            [engine, "--list-langs"], text=True).splitlines()):
        parser.error("Provide Tesseract with rus and eng")
    pages = [json.loads(line) for line in PAGES.read_text().splitlines()]
    if len(pages) != 324 or len({(p["id"], p["quality"]) for p in pages}) != len(pages):
        raise ValueError("Unexpected E7 input")
    start = perf_counter()
    with args.out.open("x", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        for record in pool.map(lambda page: run_page(engine, page), pages):
            out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    print({"pages": len(pages), "arms": LANGS, "workers": args.workers,
           "elapsed_s": perf_counter() - start})


if __name__ == "__main__":
    main()
