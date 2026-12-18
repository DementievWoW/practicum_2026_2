"""E7: local Tesseract OCR on generated Russian NER images only.

Run with the repo's ML environment, DejaVu Sans Mono, and Tesseract 5 with
local rus.traineddata. There is deliberately no PDF or corpus input option.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import PIL
from PIL import Image, ImageFilter, ImageFont

import hybrid_confirm as confirm
import v3_ocr as ocr


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/ner/ml_scraber/roadmap/ocr_e7"
QUALITIES = ("clean", "degraded")
MODES = ("gold_text", "aligned_ocr_text", "projected_boxes")
IOU = 0.5


def load_predictors():
    report_path = confirm.OUT / "hybrid-report.json"
    checkpoint = confirm.OUT / "B7/model.pt"
    e8_path = ROOT / "experiments/ner/lex-pilot/E8.pt"
    rules_path = Path(__file__).with_name("pii_rules.py")
    if (confirm.s.file_hash(report_path) != confirm.REPORT_HASH
            or confirm.s.file_hash(rules_path) != confirm.RULES_HASH):
        raise ValueError("Frozen rules or hybrid report changed")
    prior = json.loads(report_path.read_text(encoding="utf-8"))
    for path, key in ((checkpoint, "b7_sha"), (e8_path, "e8_sha"),
                      (Path(__file__).with_name("balance_hybrid.py"), "script_sha")):
        if confirm.s.file_hash(path) != prior[key]:
            raise ValueError(f"Frozen hybrid input changed: {path.name}")
    model, meta = confirm.load_checkpoint(checkpoint)
    if (meta["arm"], meta["types"], meta["train"]) != ("B7", confirm.n.TYPES, prior["train_sha"]):
        raise ValueError("Unexpected B7 checkpoint metadata")
    foundations = confirm.foundations_with_e8(e8_path)
    predictors = {"rules": foundations["no_e8"].raw}
    configs = {"rules": {"source": "no_e8"}}
    for budget, threshold in confirm.ARMS:
        key = f"e8/1/additive/{threshold:g}"
        arm, = (a for a in prior["arms"] if a["evaluation_key"] == key and a["policy"] == budget)
        if arm["calibration"]["threshold"] != threshold:
            raise ValueError(f"Unexpected threshold for {key}")
        name = f"hybrid_{budget}"
        predictors[name] = partial(confirm.predict, foundation=foundations["e8"], model=model,
                                   mode="additive", offsets=True, threshold=threshold)
        configs[name] = {"source": "e8", "mode": "additive", "offsets": True,
                         "threshold": threshold, "calibration_policy": budget}
    return predictors, configs, {"rules_sha": confirm.RULES_HASH,
                                 "hybrid_report_sha": confirm.REPORT_HASH,
                                 **{k: prior[k] for k in ("b7_sha", "e8_sha", "script_sha")}}


def layout(row):
    if not row["entities"]:
        return "decoy"
    return "form" if "\n" in row["text"] else "prose"


def degrade(path):
    """Downsample, restore the original canvas, blur, and reduce contrast."""
    with Image.open(path) as image:
        low = image.resize(tuple(max(1, n // 2) for n in image.size), Image.Resampling.BOX)
        blurred = low.resize(image.size, Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(1.1))
    blurred.point([105 + round(i * 120 / 255) for i in range(256)]).save(path, dpi=(200, 200))


def align(reference, recognized):
    ref, ref_offsets = ocr._normalize(reference)
    hyp, hyp_offsets = ocr._normalize(recognized)
    edits, diagonals = ocr._align(ref, hyp)
    back = {hyp_offsets[j]: ref_offsets[i] for j, i in diagonals.items()
            if hyp[j] != " " and ref[i] != " "}
    return edits, len(ref), back


def aligned_span(start, end, back):
    offsets = [back[i] for i in range(start, end) if i in back]
    return (offsets[0], offsets[-1] + 1) if offsets else None


def oracle_projection(gold, back, boxes):
    """Use gold NER spans/types but only OCR boxes for aligned glyphs."""
    forward = {i: j for j, i in back.items()}
    return [(label, ocr._envelope(boxes[forward[i]] for i in range(a, b) if i in forward))
            for a, b, label in gold]


def timing(values):
    return {"mean": mean(values), "p50": median(values),
            "p95": sorted(values)[(95 * len(values) + 99) // 100 - 1]}


class Slice:
    def __init__(self):
        self.docs = self.empty = self.edits = self.chars = 0
        self.ocr_ms = []
        self.missing_oracle_boxes = 0
        self.scores = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0.0]))
        self.times = defaultdict(lambda: defaultdict(list))
        self.empty_fp_docs = Counter()

    def add(self, page):
        self.docs += 1
        self.empty += not page["gold"]
        self.edits += page["character_edits"]
        self.chars += page["reference_characters"]
        self.ocr_ms.append(page["ocr_ms"])
        gold_bounds = [(t, (a, b)) for a, b, t in page["gold"]]
        gold_boxes = page["gold_boxes"]
        oracle = page["oracle_boxes"]
        self.missing_oracle_boxes += sum(box is None for _, box in oracle)
        ocr._score(self.scores["oracle_boxes"], gold_boxes,
                   [(t, box) for t, box in oracle if box is not None], ocr._iou, IOU)
        for name, result in page["predictions"].items():
            for mode in MODES:
                is_box = mode == "projected_boxes"
                ocr._score(self.scores[name, mode], gold_boxes if is_box else gold_bounds,
                           result[mode], ocr._iou if is_box else ocr._exact, IOU if is_box else 1.0)
            for stage, ms in result["latency_ms"].items():
                self.times[name][stage].append(ms)
            self.empty_fp_docs[name] += not page["gold"] and bool(result["aligned_ocr_text"])

    @staticmethod
    def summary(counts, labels):
        result = ocr._summary({label: counts[label] for label in labels})
        rows = list(result["per_class"].values())
        supported = [row for row in rows if row["gold"]]
        result.update(gold_supported_classes=len(supported),
                      classes_with_predictions=sum(bool(row["predicted"]) for row in rows),
                      classes_with_tp=sum(bool(row["matched"]) for row in rows),
                      macro_f1_supported=mean(row["f1"] for row in supported) if supported else None,
                      macro_q_supported=mean(row["q"] for row in supported) if supported else None)
        return result

    def report(self, labels, names):
        return {"images": self.docs, "negative_images": self.empty,
                "cer": self.edits / self.chars, "character_edits": self.edits,
                "reference_characters": self.chars, "ocr_latency_ms": timing(self.ocr_ms),
                "oracle_boxes": {**self.summary(self.scores["oracle_boxes"], labels),
                                 "gold_without_any_projected_box": self.missing_oracle_boxes},
                "predictors": {name: {
                    **{mode: self.summary(self.scores[name, mode], labels) for mode in MODES},
                    "ocr_negative_images_with_predictions": self.empty_fp_docs[name],
                    "latency_ms": {stage: timing(values) for stage, values in self.times[name].items()},
                } for name in names}}


def elapsed(started):
    return 1000 * (perf_counter() - started)


def detect(predict, text, labels):
    started = perf_counter()
    result = sorted(predict(text))
    ms = elapsed(started)
    ocr._validate(result, text)
    if any(label not in labels for _, _, label in result):
        raise ValueError("Prediction outside the 51-class inventory")
    return result, ms


def run(rows, predictors, labels, engine, font, output):
    slices = defaultdict(Slice)
    samples = {}
    for predict in predictors.values():
        predict(rows[0]["text"])
    with TemporaryDirectory(prefix="e7-ocr-") as temp, (output / "pages.jsonl").open("x", encoding="utf-8") as audit:
        image = Path(temp) / "synthetic.png"
        for row in sorted(rows, key=lambda x: x["id"]):
            text = row["text"]
            gold = sorted((e["start"], e["end"], e["type"]) for e in row["entities"])
            ocr._validate(gold, text)
            clean = {name: detect(predict, text, labels) for name, predict in predictors.items()}
            glyphs = ocr._render(text, image, font)
            gold_boxes = [(label, ocr._envelope(glyphs[a:b])) for a, b, label in gold]
            kind = layout(row)
            for quality in QUALITIES:
                if quality == "degraded":
                    degrade(image)
                started = perf_counter()
                recognized, boxes = ocr._ocr(engine, image)
                ocr_ms = elapsed(started)
                edits, chars, back = align(text, recognized)
                oracle = oracle_projection(gold, back, boxes)
                predictions = {}
                for name, predict in predictors.items():
                    gold_pred, gold_ms = clean[name]
                    recognized_pred, predict_ms = detect(predict, recognized, labels)
                    started = perf_counter()
                    projected = [(t, ocr._envelope(boxes[a:b])) for a, b, t in recognized_pred]
                    projection_ms = elapsed(started)
                    predictions[name] = {
                        "gold_text": [(t, (a, b)) for a, b, t in gold_pred],
                        "ocr_spans": recognized_pred,
                        "aligned_ocr_text": [(t, aligned_span(a, b, back)) for a, b, t in recognized_pred],
                        "projected_boxes": projected,
                        "latency_ms": {"gold_text": gold_ms, "ocr_text_predictor": predict_ms,
                                       "box_projection": projection_ms,
                                       "image_pipeline": ocr_ms + predict_ms + projection_ms},
                    }
                key = f"{quality}/{kind}"
                if key not in samples:
                    samples[key] = {"id": row["id"], "png": f"{quality}_{kind}.png"}
                    shutil.copyfile(image, output / samples[key]["png"])
                page = {"id": row["id"], "layout": kind, "quality": quality, "gold_text": text,
                        "ocr_text": recognized, "ocr_char_boxes": boxes, "gold": gold,
                        "gold_boxes": gold_boxes, "oracle_boxes": oracle,
                        "character_edits": edits, "reference_characters": chars, "ocr_ms": ocr_ms,
                        "png_sha256": confirm.s.file_hash(image), "predictions": predictions}
                audit.write(json.dumps(page, ensure_ascii=False, separators=(",", ":")) + "\n")
                for group in (quality, key):
                    slices[group].add(page)
    return {key: value.report(labels, predictors) for key, value in slices.items()}, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tesseract", default="tesseract", help="Local binary or command on PATH")
    parser.add_argument("--output", type=Path, default=OUT, help="New artifact directory")
    args = parser.parse_args()
    engine = shutil.which(args.tesseract)
    if engine is None:
        parser.error("Local Tesseract binary not found")
    engine = str(Path(engine).resolve())
    version = subprocess.check_output([engine, "--version"], text=True).splitlines()[0]
    langs = subprocess.check_output([engine, "--list-langs"], text=True).splitlines()
    if "rus" not in langs:
        parser.error("Local rus.traineddata not found (check TESSDATA_PREFIX)")
    font = ImageFont.truetype("DejaVuSansMono.ttf", 32)
    confirm.torch.set_num_threads(1)
    confirm.torch.set_num_interop_threads(1)
    labels = confirm.n.LABELS
    rows = confirm.generate()
    coverage = Counter(e["type"] for row in rows for e in row["entities"])
    if (any(not row["synthetic"] for row in rows) or len({row["id"] for row in rows}) != len(rows)
            or len(labels) != 51 or coverage != dict.fromkeys(labels, 6)):
        raise ValueError("Unexpected synthetic input or class coverage")
    started = perf_counter()
    predictors, configs, hashes = load_predictors()
    load_ms = elapsed(started)
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    with confirm.torch.inference_mode():
        results, samples = run(rows, predictors, labels, engine, font, args.output)
    report = {
        "experiment": "E7 real local OCR; built-in synthetic images only; no corpus or PDF input",
        "protocol": {
            "source": "hybrid_confirm.generate(); reused confirmation text, no claim of a new holdout",
            "layout": "Structured field forms and wrapped prose, plus entity-free decoys",
            "render": "DejaVu Sans Mono 32 px, 76 columns, grayscale PNG at 200 dpi",
            "degraded": "Half-scale BOX, original-canvas BILINEAR, Gaussian blur radius 1.1 px, gray levels 105..225",
            "recognition": "Tesseract rus, PSM 6, hOCR character boxes; one OMP thread",
            "cer": "Sum of Levenshtein edits / sum of gold chars after whitespace collapse; case and punctuation retained",
            "text": "Exact typed half-open spans; OCR spans map back via edit-distance diagonals, ignoring whitespace. Unmapped predictions count as FP.",
            "boxes": "Half-open pixel envelopes over OCR glyph boxes, independent of text alignment; typed one-to-one matching at IoU >= 0.5, maximizing match count then IoU.",
            "oracle": "Gold spans/types mapped to available OCR glyph boxes by the same edit alignment; no-box gold is a miss. Diagnostic with perfect labels, not a strict upper bound on arbitrary box predictors.",
            "scores": "Local synthetic micro and supported-class macro diagnostics only. Box Q = F1 times mean matched IoU. Not official Score = 0.7 Q_text + 0.3 Q_img; CER and time are separate.",
            "time": "Wall ms; OCR includes process startup and hOCR parsing. Image pipeline sums OCR, NER and box projection; excludes synthetic rendering, alignment, model loading and scoring. Gold timings are reused across paired variants.",
        },
        "environment": {"ocr": version, "python": platform.python_version(), "pillow": PIL.__version__,
                        "torch": confirm.torch.__version__, "machine": platform.machine(),
                        "cpu_affinity_count": len(os.sched_getaffinity(0)), "torch_threads": 1},
        "source_documents": len(rows), "gold_per_source_class": dict(sorted(coverage.items())),
        "predictor_configs": configs, "sha256": {**hashes, "benchmark": confirm.s.file_hash(__file__),
                                                "synthetic_source": confirm.s.file_hash(confirm.__file__),
                                                "ocr_helpers": confirm.s.file_hash(ocr.__file__),
                                                "font": confirm.s.file_hash(font.path)},
        "predictor_load_ms": load_ms, "run_wall_ms": elapsed(started),
        "audit": "pages.jsonl", "sample_images": samples, "slices": results,
    }
    confirm.save(args.output / "report.json", report)
    print(args.output / "report.json")


if __name__ == "__main__":
    main()
