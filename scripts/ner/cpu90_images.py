"""Score E7 per printed line and separate OCR, alignment and detector losses."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch

import cpu90_audit as audit
import cpu90_fields as fields
import cpu90_ocr as replay
import cpu90_text as text_eval
import roadmap_ocr as e7
import scraber80
import v3_ocr as geo


def by_line(text, boxes, spans):
    """Split an OCR prediction at recognized line breaks, with original glyph boxes."""
    for a, b, label in sorted(spans):
        ends = [i for i in range(a, b) if text[i] == "\n"] + [b]
        for end in ends:
            box = geo._envelope(boxes[a:end])
            if box:
                yield label, box
            a = end + 1


def text_iou(a, b):
    if b is None:
        return 0.0
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0]))


class Scores:
    def __init__(self):
        self.totals = defaultdict(lambda: [0, 0, 0, 0.0])
        self.negative = self.false_alarms = 0

    def add(self, gold, predictions, similarity):
        geo._score(self.totals, gold, predictions, similarity, 0.5)
        self.negative += not gold
        self.false_alarms += not gold and bool(predictions)

    def report(self, details=False):
        result = geo._summary(self.totals)
        classes = result["per_class"]
        return {"Q_active": statistics.mean(r["q"] for r in classes.values()) if classes else None,
                "classes": len(classes), "negative_pages": self.negative,
                "empty_fp": self.false_alarms, "micro": result["micro"],
                **({"per_class": classes} if details else {})}


def evaluate(pages, lang, predict, variants=fields.variants):
    scores = defaultdict(Scores)
    edits = chars = 0
    ocr_ms = []
    for page, cache in pages:
        if lang == "rus":
            text, boxes = page["ocr_text"], page["ocr_char_boxes"]
            ocr_ms.append(page["ocr_ms"])
        else:
            arm = cache["arms"][lang]
            text, boxes = arm["text"], arm["boxes"]
            ocr_ms.append(arm["ms"])
        distance, length, back = e7.align(page["gold_text"], text)
        edits += distance
        chars += length
        gold = [(k, (a, b)) for a, b, k in page["gold"]]
        truth = cache["gold_lines"]
        forward = {i: j for j, i in back.items()}
        oracle = []
        for a, b, k in page["gold"]:
            offsets = [forward[i] for i in range(a, b) if i in forward]
            if offsets:
                oracle.extend(by_line(text, boxes, [(offsets[0], offsets[-1] + 1, k)]))
        scores["oracle/lines"].add(truth, oracle, geo._iou)
        for name, result in variants(text, predict(text)).items():
            text_eval.validate(text, result)
            aligned = [(k, e7.aligned_span(a, b, back)) for a, b, k in sorted(result)]
            projected = list(by_line(text, boxes, result))
            scores[f"{name}/aligned"].add(gold, aligned, text_iou)
            scores[f"{name}/lines"].add(truth, projected, geo._iou)
            scores[f"{name}/{page['layout']}"].add(truth, projected, geo._iou)
            scores[f"{name}/{page['quality']}"].add(truth, projected, geo._iou)
    return {"pages": len(pages), "cer": edits / chars, "ocr_ms": e7.timing(ocr_ms),
            "ocr_time_source": "historical" if lang == "rus" else "parallel replay",
            "results": {k: v.report(k.endswith("/lines")) for k, v in scores.items()}}


def read_pages(path):
    def records(p):
        return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()]
    pairs = list(zip(records(replay.PAGES), records(path), strict=True))
    if len(pairs) != 324:
        raise ValueError("Incomplete E7")
    for page, cache in pairs:
        if (page["id"], page["quality"], page["png_sha256"]) != (
                cache["id"], cache["quality"], cache["png"]):
            raise ValueError("Mismatched OCR cache")
        if not all(k in audit.LABELS for k, _ in cache["gold_lines"]):
            raise ValueError("Unknown gold type")
    return pairs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("lang", choices=["gold", "rus", *replay.LANGS])
    parser.add_argument("out", type=Path)
    parser.add_argument("--context", action="store_true")
    args = parser.parse_args()
    pages = read_pages(args.cache)
    import cpu90_context
    variants = cpu90_context.variants if args.context else fields.variants
    predict, _ = audit.load()
    start = perf_counter()
    if args.lang == "gold":
        rows = [{"text": p["gold_text"], "entities": [
            {"start": a, "end": b, "type": k} for a, b, k in p["gold"]]}
            for p, _ in pages if p["quality"] == "clean"]
        report = text_eval.compare(rows, predict, variants)
        print({k: r["Q51"] for k, r in report["results"].items()})
    else:
        report = evaluate(pages, args.lang, predict, variants)
        print(args.lang, "cer", report["cer"], {k: r["Q_active"] for k, r in
              report["results"].items() if k.endswith("/lines")})
    report["elapsed_eval_s"] = perf_counter() - start
    report["hashes"] = {p.name: scraber80.file_hash(p) for p in (
        replay.PAGES, Path(replay.__file__), Path(fields.__file__), Path(geo.__file__),
        Path(e7.__file__), Path(text_eval.__file__), Path(audit.__file__), Path(__file__),
        Path(cpu90_context.__file__))}
    audit.save(args.out, report)


if __name__ == "__main__":
    main()
