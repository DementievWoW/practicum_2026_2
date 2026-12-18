"""Local Russian OCR benchmark for synthetic NER documents.

Requires Pillow, SciPy, DejaVu Sans Mono, and Tesseract 5 on PATH with
``rus.traineddata`` installed (or selected via ``TESSDATA_PREFIX``).
"""

import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from statistics import mean
from time import perf_counter
from xml.etree import ElementTree

from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment


_LIMIT = 60
_IMAGE_IOU = 0.5


def _envelope(boxes):
    boxes = [box for box in boxes if box is not None]
    if not boxes:
        return None
    left, top, right, bottom = zip(*boxes)
    return min(left), min(top), max(right), max(bottom)


def _render(text, path, font):
    margin, columns = 24, 76
    advance = round(font.getlength("0"))
    line_height = sum(font.getmetrics()) + 8
    layout = []
    col = line = width = 0
    for token in re.finditer(r"\r\n|[\r\n]|[^\S\r\n]+|\S+", text):
        value = token[0]
        if value in ("\r\n", "\r", "\n"):
            col, line = 0, line + 1
            continue
        if not value.isspace() and col and col + len(value) > columns:
            col, line = 0, line + 1
        for offset, char in enumerate(value, token.start()):
            if col >= columns:
                col, line = 0, line + 1
            if not char.isspace():
                layout.append((offset, char, margin + col * advance, margin + line * line_height))
            col += 4 if char == "\t" else 1
            width = max(width, min(col, columns))

    boxes = [None] * len(text)
    with Image.new("L", (2 * margin + width * advance, 2 * margin + (line + 1) * line_height), 255) as image:
        draw = ImageDraw.Draw(image)
        glyph_bounds = {}
        for offset, char, x, y in layout:
            draw.text((x, y), char, font=font, fill=0)
            if char not in glyph_bounds:
                mask, (dx, dy) = font.getmask2(char, mode="L")
                bounds = mask.getbbox()
                glyph_bounds[char] = (tuple(v + d for v, d in zip(bounds, (dx, dy, dx, dy)))
                                      if bounds else None)
            bounds = glyph_bounds[char]
            if bounds:
                boxes[offset] = tuple(v + d for v, d in zip(bounds, (x, y, x, y)))
        image.save(path, dpi=(200, 200))
    return boxes


def _ocr(engine, path):
    try:
        result = subprocess.run(
            [engine, str(path.resolve()), "stdout", "-l", "rus", "--psm", "6",
             "-c", "hocr_char_boxes=1", "hocr"],
            capture_output=True, encoding="utf-8", check=True, timeout=60,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Tesseract Russian OCR failed: {exc.stderr.strip()}") from exc
    return _parse_hocr(result.stdout)


def _parse_hocr(markup):
    text, boxes = [], []
    for line in ElementTree.fromstring(markup).iter():
        if "ocr_line" not in line.get("class", "").split():
            continue
        separator = "\n" if text else ""
        for word in line.iter():
            if "ocrx_word" not in word.get("class", "").split():
                continue
            chars = [node for node in word.iter() if node.get("class") == "ocrx_cinfo"]
            if not chars and "".join(word.itertext()).strip():
                raise RuntimeError("Tesseract hOCR did not provide character boxes")
            if not chars:
                continue
            if separator:
                text.append(separator)
                boxes.append(None)
            for char in chars:
                value = "".join(char.itertext())
                coords = char.attrib["title"].split(";", 1)[0].split()
                box = tuple(map(int, coords[1:]))
                text.append(value)
                boxes.extend([box] * len(value))
            separator = " "
    return "".join(text), boxes


def _normalize(text):
    """Collapse whitespace for CER/alignment, retaining original character indices."""
    chars, offsets = [], []
    for token in re.finditer(r"\s+|\S", text):
        if token[0].isspace():
            if not chars or token.end() == len(text):
                continue
            chars.append(" ")
        else:
            chars.append(token[0])
        offsets.append(token.start())
    return "".join(chars), offsets


def _align(reference, hypothesis):
    """Unit-cost Levenshtein distance and diagonal hypothesis-to-reference map."""
    m, n = len(reference), len(hypothesis)
    prefix = 0
    while prefix < min(m, n) and reference[prefix] == hypothesis[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(m, n) - prefix and reference[m - 1 - suffix] == hypothesis[n - 1 - suffix]:
        suffix += 1
    mapping = dict(zip(range(prefix), range(prefix)))
    mapping.update(zip(range(n - suffix, n), range(m - suffix, m)))
    a, b = reference[prefix:m - suffix], hypothesis[prefix:n - suffix]
    if not a or not b:
        return len(a) + len(b), mapping

    # Keep one cost row and one byte per cell for deterministic traceback.
    prev = list(range(len(b) + 1))
    trace = [bytearray([2]) * (len(b) + 1)]
    for i, ca in enumerate(a, 1):
        row, moves = [i], bytearray(len(b) + 1)
        moves[0] = 1
        for j, cb in enumerate(b, 1):
            diagonal = prev[j - 1] + (ca != cb)
            delete, insert = prev[j] + 1, row[-1] + 1
            if diagonal <= delete and diagonal <= insert:
                row.append(diagonal)
            elif delete <= insert:
                row.append(delete)
                moves[j] = 1
            else:
                row.append(insert)
                moves[j] = 2
        trace.append(moves)
        prev = row
    i, j = len(a), len(b)
    while i or j:
        move = trace[i][j]
        if move == 0:
            mapping[prefix + j - 1] = prefix + i - 1
            i, j = i - 1, j - 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    return prev[-1], mapping


def _trim(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while start < end and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _iou(a, b):
    if a is None or b is None:
        return 0.0
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def _exact(a, b):
    return float(a is not None and a == b)


def _score(totals, gold, predictions, similarity, threshold):
    expected, actual = defaultdict(list), defaultdict(list)
    for label, region in gold:
        expected[label].append(region)
    for label, region in predictions:
        actual[label].append(region)
    for label in sorted(expected.keys() | actual.keys()):
        refs, preds = expected[label], actual[label]
        ng, np = len(refs), len(preds)
        counts = totals[label]
        counts[0] += ng
        counts[1] += np
        if not ng or not np:
            continue
        ious = [[similarity(a, b) for b in preds] for a in refs]
        # Prioritize match count, then total IoU. Zero-weight edges are not matches.
        bonus = min(ng, np) + 1
        weights = [[bonus + iou if iou >= threshold else 0 for iou in row] for row in ious]
        rows, cols = linear_sum_assignment(weights, maximize=True)
        for i, j in zip(rows, cols):
            if weights[i][j]:
                counts[2] += 1
                counts[3] += ious[i][j]


def _metrics(gold, predicted, matched, iou_sum):
    f1 = 2 * matched / (gold + predicted) if gold + predicted else 0.0
    mean_iou = iou_sum / matched if matched else 0.0
    return {"gold": gold, "predicted": predicted, "matched": matched,
            "precision": matched / predicted if predicted else 0.0,
            "recall": matched / gold if gold else 0.0, "f1": f1,
            "mean_matched_iou": mean_iou, "q": f1 * mean_iou}


def _summary(totals):
    micro = [sum(counts[i] for counts in totals.values()) for i in range(4)]
    return {"micro": _metrics(*micro),
            "per_class": {label: _metrics(*counts) for label, counts in sorted(totals.items())}}


def _validate(spans, text):
    for start, end, label in spans:
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text)
                or not isinstance(label, str) or not label):
            raise ValueError("spans require nonempty, in-range integer offsets and a nonempty string type")


def evaluate(rows, predictors, out):
    """Evaluate the first 60 synthetic rows; predictors receive only a text string.

    Gold and predicted spans use half-open Python string offsets. ``out`` is an
    existing dedicated pathlib.Path. Each document writes a PNG and a JSON
    sidecar (half-open pixel boxes, origin at top left); same names are replaced
    on rerun. No artifacts are written for empty input.

    ``clean`` is exact typed span detection on source text. ``ocr_text`` uses
    exact typed spans after back-projecting OCR predictions by edit alignment
    (whitespace at span boundaries and unaligned OCR insertions do not define
    boundaries). Fully lost gold spans remain misses. CER collapses whitespace
    but preserves case and punctuation. ``image`` matches gold render boxes to
    OCR prediction boxes, independently of alignment, at IoU >= 0.5. Each box
    encloses the visible characters of its span, including across lines. Scores
    are micro and per class, with one-to-one matches per document and type.
    Latencies are mean wall-clock milliseconds per document, with OCR shared
    across predictors and predictor latency measured separately.
    """
    if not out.is_dir():
        raise ValueError("out must be an existing dedicated OCR output directory")
    docs = rows[:_LIMIT]
    engine, font = None, None
    if docs:
        engine = shutil.which("tesseract")
        if engine is None:
            raise RuntimeError("Tesseract 5 with Russian language data (rus) is required on PATH")
        font = ImageFont.truetype("DejaVuSansMono.ttf", 32)

    stats = {name: {mode: defaultdict(lambda: [0, 0, 0, 0.0])
                    for mode in ("clean", "ocr_text", "image")} for name in predictors}
    timings = {name: ([], []) for name in predictors}
    artifacts, ocr_ms = [], []
    edits = reference_chars = 0
    for index, row in enumerate(docs):
        clean = row["text"]
        gold = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
        _validate(gold, clean)
        png = out / f"ocr_{index:03d}.png"
        sidecar = png.with_suffix(".json")
        clean_boxes = _render(clean, png, font)
        start = perf_counter()
        recognized, ocr_boxes = _ocr(engine, png)
        ocr_ms.append((perf_counter() - start) * 1000)

        ref, ref_offsets = _normalize(clean)
        hyp, hyp_offsets = _normalize(recognized)
        distance, aligned = _align(ref, hyp)
        edits += distance
        reference_chars += len(ref)
        back = {hyp_offsets[j]: ref_offsets[i] for j, i in aligned.items()
                if hyp[j] != " " and ref[i] != " "}
        gold_image = [(t, _envelope(clean_boxes[a:b])) for a, b, t in sorted(gold)]
        sidecar.write_text(json.dumps({
            "gold": [{"start": a, "end": b, "type": t, "box": box}
                     for (a, b, t), (_, box) in zip(sorted(gold), gold_image)],
            "ocr_text": recognized, "ocr_char_boxes": ocr_boxes,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        artifacts.append({"png": png.name, "json": sidecar.name})

        for name, predict in predictors.items():
            start = perf_counter()
            clean_pred = predict(clean)
            timings[name][0].append((perf_counter() - start) * 1000)
            start = perf_counter()
            ocr_pred = predict(recognized)
            timings[name][1].append((perf_counter() - start) * 1000)
            _validate(clean_pred, clean)
            _validate(ocr_pred, recognized)
            projected = []
            for a, b, label in sorted(ocr_pred):
                offsets = [back[i] for i in range(a, b) if i in back]
                projected.append((label, (offsets[0], offsets[-1] + 1) if offsets else None))
            scores = stats[name]
            _score(scores["clean"], [(t, (a, b)) for a, b, t in sorted(gold)],
                   [(t, (a, b)) for a, b, t in sorted(clean_pred)], _exact, 1.0)
            _score(scores["ocr_text"], [(t, _trim(clean, a, b)) for a, b, t in sorted(gold)],
                   projected, _exact, 1.0)
            _score(scores["image"], gold_image,
                   [(t, _envelope(ocr_boxes[a:b])) for a, b, t in sorted(ocr_pred)], _iou, _IMAGE_IOU)

    return {
        "documents": len(docs), "engine": "tesseract", "language": "rus", "artifacts": artifacts,
        "cer": edits / reference_chars if reference_chars else (None if edits else 0.0),
        "character_edits": edits, "reference_characters": reference_chars,
        "image_iou_threshold": _IMAGE_IOU, "ocr_latency_ms": mean(ocr_ms) if ocr_ms else None,
        "predictors": {name: {
            **{mode: _summary(totals) for mode, totals in scores.items()},
            "latency_ms": {"clean": mean(timings[name][0]) if docs else None,
                           "ocr_text": mean(timings[name][1]) if docs else None},
        } for name, scores in stats.items()},
    }
