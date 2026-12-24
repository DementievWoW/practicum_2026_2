"""Offline CPU inference for text, raster images and individual PDF pages."""
import argparse
import io
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, islice
from pathlib import Path

import joblib
import torch
from PIL import Image

import c200_train
import cpu90_answers
import cpu90_context
import cpu90_fields
import cpu90_glyphs
import cpu90_links
import cpu90_orientation
import cpu90_pages
import cpu90_pairs
import cpu90_places
import cpu90_precision
import cpu90_prose
import cpu90_records
import cpu90_relations
import cpu90_scope
import cpu90_evidence
import cpu90_employment
import cpu90_geography
import cpu90_issuance
import cpu90_references
import cpu90_semantics
import cpu90_typography
import scraber80
import v3_ocr


FIELD_STAGES = (cpu90_semantics, cpu90_geography, cpu90_issuance, cpu90_employment, cpu90_references)
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "experiments/ner"
C200 = ARTIFACTS / "ml_scraber/c200"
WEIGHTS = {
    ARTIFACTS / "lex-pilot/E8.pt": "5bf9cc3e19778e22ea447872b84b1b046a017c205a69ff8ebe1397c5d1ffa11a",
    C200 / "sparse.pt": "6a97239c0b1e4878aea2ed2ebd84e5433b4da5b3c1df31b36a352931b901a473",
    C200 / "verifier.joblib": "6c88edf560879961094635ee70a33753ec99abccf4b318d02d60b9a51f6cb762",
}


def categories():
    data = (ROOT / "extracted/docs/classes.md").read_text(encoding="utf-8")
    result = {}
    for line in data.splitlines():
        code = re.match(r"^\|[^|]*\(\x60([^\x60]+)\x60\)", line)
        if code:
            result[code[1]] = line.rstrip("| ").rsplit("|", 1)[-1].strip()
    if set(result) != set(scraber80.inventory()[0]) or not all(result.values()):
        raise ValueError("Class guide and model inventory disagree")
    return result


REQUEST = re.compile(
    r"(?:уточните|проверьте|скажите|назовите|укажите|заполните|введите|сообщите|"
    r"подтвердите|напишите|please|provide|confirm|enter|specify)", re.I)
IDENTIFIER = {"ПАСПОРТ_НОМЕР", "ВУ_НОМЕР", "ИНН_ФЛ", "ИНН_ЮЛ", "СЧЕТ",
              "КОРР_СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ", "БИК", "ОГРН"}
LOOKALIKES = {"ИНДЕКС", "ДОМ_КВАРТИРА", "СЧЕТ", "КОРР_СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ"}


def publish(text, base):
    result = cpu90_context.extend(text, base)
    for a, b, label in cpu90_links.linked(text):
        conflicts = {(x, y, k) for x, y, k in result if x < b and y > a}
        if all((a <= x < y <= b and k in cpu90_fields.REPLACE.get(label, ()))
               or (a == x and b == y and label in IDENTIFIER and k in LOOKALIKES)
               for x, y, k in conflicts):
            result.difference_update(conflicts)
            result.add((a, b, label))
    for span in tuple(result):
        a, b, kind = span
        if kind == "URL" and not any(ch.isalnum() for ch in text[a:b]):
            result.remove(span)
        if kind in {"ИМЯ", "ФАМИЛИЯ"} and REQUEST.fullmatch(text[a:b]):
            # Only an imperative starting an utterance, never a value inside a field.
            if (not text[text.rfind("\n", 0, a) + 1:a].strip(" \t—–-")
                    and re.match(r"(?:,\s*пожалуйста\b|[ \t]+(?:ваш\w*|сво\w*|поле|the|your)\b)",
                                 text[b:b+32], re.I)):
                result.remove(span)
    return result


class Detector:
    def __init__(self, *, device="cpu"):
        self.categories = categories()
        for path, digest in WEIGHTS.items():
            if scraber80.file_hash(path) != digest:
                raise ValueError(f"Incorrect checkpoint: {path.name}")
        self.engine = c200_train.load_engine(device=device)
        self.verifier = joblib.load(C200 / "verifier.joblib")
        # Populate the compact E8 lookup table once before forking workers.
        _ = self.engine._e8

    @torch.inference_mode()
    def spans(self, text, *, document_page=False, ocr=False):
        if not text.strip():
            return []
        base = cpu90_precision.predict(text, self.engine, self.verifier, self.categories)
        base = {s for s in base if s[2] in self.categories}
        predictions = cpu90_prose.extend(text, publish(text, base))
        predictions = cpu90_relations.apply(text, predictions, cpu90_relations.candidates(text))
        predictions = cpu90_answers.apply(text, predictions, cpu90_answers.candidates(text))
        predictions = cpu90_records.apply(text, predictions, cpu90_records.candidates(text))
        predictions = cpu90_typography.apply(text, predictions, cpu90_typography.candidates(text))
        predictions = cpu90_scope.apply(text, predictions, cpu90_scope.candidates(text))
        predictions = cpu90_evidence.apply(text, predictions, cpu90_evidence.candidates(text))
        predictions = cpu90_places.apply(text, predictions, cpu90_places.candidates(text))
        predictions = cpu90_pairs.apply(text, predictions, cpu90_pairs.candidates(text))
        for stage in FIELD_STAGES:
            predictions = stage.extend(text, predictions)
        if document_page:
            predictions = cpu90_pages.extend(text, predictions)
        if ocr:
            predictions = cpu90_glyphs.extend(text, predictions)
        output = []
        last_end = 0
        for start, end, kind in sorted(predictions):
            if not last_end <= start < end <= len(text):
                raise ValueError("Invalid prediction interval")
            # Fixed source tiers, not calibrated posterior probabilities.
            data = {"type": kind, "category": self.categories[kind],
                    "confidence": 0.85 if (start, end, kind) in base else 0.80}
            output.append((start, end, data))
            last_end = end
        return output

    def text(self, row):
        return {"id": row["id"], "entities": [
            {"start": a, "end": b, **data} for a, b, data in self.spans(row["text"])]}

    def image(self, path, page):
        pdf = path.suffix.lower() == ".pdf"
        if pdf:
            index = str(page + 1)
            raw = subprocess.run(
                ["pdftoppm", "-r", "150", "-f", index, "-l", index, "-singlefile", "-png", str(path)],
                stdout=subprocess.PIPE, check=True).stdout
        else:
            raw = path.read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            width, height = im.size
        layer = cpu90_pages.text_layer(path, index, width, height, raw) if pdf else None
        scan = pdf and not layer and min(width, height) >= 800
        if layer:
            text, boxes = layer
        else:
            text, boxes = cpu90_orientation.read(raw, width, height, scan)
        if len(boxes) != len(text):
            raise ValueError("OCR glyph mapping failed")
        spans = self.spans(text, document_page=pdf, ocr=not layer)
        entities = project(spans, text, boxes, width, height, margin=.2 if scan else 0)
        return {"id": path.stem, "page": page, "entities": entities}


def project(spans, text, boxes, width, height, margin=0, *, envelope=v3_ocr._envelope):
    entities = []
    for a, b, data in spans:
        start = a
        for end in chain((i for i in range(a, b) if text[i] == "\n"), (b,)):
            bounds = envelope(boxes[start:end])
            start = end + 1
            if bounds is None:
                continue
            x, y, right, bottom = bounds
            dy = round((bottom-y) * margin)
            box = [max(0, x), max(0, y-dy), min(width, right), min(height, bottom+dy)]
            if box[0] < box[2] and box[1] < box[3]:
                entities.append({"bbox": box, **data})
    return entities


def page_count(path):
    if path.suffix.lower() != ".pdf":
        return 1
    metadata = subprocess.run(["pdfinfo", str(path)], env={**os.environ, "LC_ALL": "C"},
                              check=True, stdout=subprocess.PIPE).stdout
    match = re.search(rb"^Pages:\s+(\d+)", metadata, re.M)
    if not match or int(match[1]) < 1:
        raise ValueError("PDF page count is unavailable")
    return int(match[1])


def tasks(root):
    # Interleave image and text work so short inputs can run during OCR.
    def pages():
        folder = root / "images"
        # The public example archive calls this directory "imgs". Prefer the
        # contest layout when both exist so a page is never scheduled twice.
        if not folder.is_dir():
            folder = root / "imgs"
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}:
                    for page in range(page_count(path)):
                        yield ("img", path, page)

    def records():
        path = root / "text_input.jsonl"
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield ("text", json.loads(line))

    picture, text = pages(), records()
    while True:
        item = next(picture, None)
        if item is None:
            yield from text
            return
        yield item
        item = next(text, None)
        if item is None:
            yield from picture
            return
        yield item


# Linux competition image. The read-only model is shared by copy-on-write.
_detector = None


def infer(task):
    kind, *args = task
    result = _detector.text(*args) if kind == "text" else _detector.image(*args)
    return kind, json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def available_cpus():
    cpus = len(os.sched_getaffinity(0))
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        limit, period = quota.read_text().split()
        if limit != "max":
            cpus = min(cpus, max(1, (int(limit) + int(period) - 1) // int(period)))
    return cpus


def parallel(items, workers):
    initial = list(islice(items, workers))
    workers = min(workers, len(initial))
    if workers < 2:
        yield from map(infer, chain(initial, items))
        return
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        # Keep a bounded queue and emit in input order regardless of completion order.
        pending = deque(pool.submit(infer, item) for item in initial)
        for item in items:
            pending.append(pool.submit(infer, item))
            if len(pending) >= 4 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def main(detector_factory=None):
    global _detector
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"),
                        default=os.environ.get("PRACTICUM_DEVICE", "cpu"),
                        help="LexTCN device; OCR and other stages stay on CPU")
    parser.add_argument("--check-coordinates", type=Path, metavar="LABEL_DIR",
                        help="After inference, compare outputs to labelled text and/or images")
    parser.add_argument("--coordinate-report", type=Path, metavar="JSON",
                        help="Write detailed overlap metrics outside the prediction directory")
    args = parser.parse_args()
    if args.device not in ("cpu", "cuda", "auto"):
        parser.error("PRACTICUM_DEVICE must be cpu, cuda or auto")
    cuda_available = args.device != "cpu" and torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        parser.error("CUDA is unavailable; use CUDA PyTorch and expose a GPU with docker run --gpus all")
    if cuda_available and args.workers not in (None, 1):
        parser.error("CUDA requires --workers 1: the CPU worker pool uses fork")
    workers = args.workers if args.workers is not None else (1 if cuda_available else available_cpus())
    root = args.input.resolve()
    if not root.is_dir() or root == args.output.resolve() or workers < 1:
        parser.error("Provide an input directory, a distinct output directory and positive workers")
    if args.coordinate_report and not args.check_coordinates:
        parser.error("--coordinate-report requires --check-coordinates LABEL_DIR")
    if args.coordinate_report and (args.coordinate_report.exists() or
                                   args.coordinate_report.resolve().is_relative_to(args.output.resolve())):
        parser.error("Choose a new report file outside the prediction directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    factory = detector_factory or Detector
    _detector = factory(device="cuda") if cuda_available else factory()
    if args.device != "cpu":
        print(f"LexTCN device: {'cuda' if cuda_available else 'cpu'}", file=sys.stderr)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "text_pred.jsonl").open("w", encoding="utf-8") as text, \
         (args.output / "img_pred.jsonl").open("w", encoding="utf-8") as image:
        files = {"text": text, "img": image}
        for kind, line in parallel(tasks(root), workers):
            files[kind].write(line + "\n")
    # Evaluate only after both output files are closed. Workers never receive labels.
    if args.check_coordinates:
        command = [sys.executable, "-IB", str(ROOT / "scripts" / "score.py"),
                   "--classes", str(ROOT / "extracted/docs/classes.md"),
                   "--pred-dir", str(args.output), "--check-coordinates"]
        text_gt = args.check_coordinates / "text_labels.jsonl"
        image_gt = args.check_coordinates / "imgs_labels.jsonl"
        if text_gt.is_file():
            command.extend(["--text-gt", str(text_gt), "--text-input", str(root / "text_input.jsonl")])
        if image_gt.is_file():
            command.extend(["--img-gt", str(image_gt)])
        if not (text_gt.is_file() or image_gt.is_file()):
            parser.error("No text_labels.jsonl or imgs_labels.jsonl in the reference directory")
        if args.coordinate_report:
            command.extend(["--coordinate-report", str(args.coordinate_report)])
        subprocess.run(command, check=True)
