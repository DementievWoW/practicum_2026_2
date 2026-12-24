"""Reproducible 30b pipeline. All text positions refer to the unmodified input."""

import io
import subprocess

import cpu90_orientation as orientation
import cpu90_pages
import cpu90_runtime as runtime
import numpy as np
from PIL import Image

from . import (
    address_numbers,
    job_titles,
    log_fields,
    page_fields,
    reread,
    subtypes,
    tables,
)


def layout_profile(raw):
    """Estimate text density and dominant line direction from ink projections."""
    with Image.open(io.BytesIO(raw)) as im:
        tiny = im.convert("L").resize((360, 360), Image.Resampling.BILINEAR)
    ink = np.asarray(tiny) < 195
    rows, cols = ink.sum(axis=1), ink.sum(axis=0)
    fraction = min(float(np.mean(rows >= 5)), float(np.mean(cols >= 5)))
    ratio = (np.sum(cols.astype(float) ** 2) + 1) / (np.sum(rows.astype(float) ** 2) + 1)
    return fraction, ratio


def policy(page):
    raw, width, height, layer, pdf = page
    if not pdf or layer or min(width, height) < 800:
        return False, 0
    fraction, ratio = layout_profile(raw)
    return ratio <= 1, 0.2 if fraction >= 0.2 and ratio <= 1 else 0


def horizontal(page):
    raw, width, height, layer, pdf = page
    if not pdf or layer or min(width, height) < 800 or policy(page)[0]:
        return page, 0
    buf = io.BytesIO()
    with Image.open(io.BytesIO(raw)) as im:
        im.transpose(Image.Transpose.ROTATE_90).save(buf, "PNG")
    return (buf.getvalue(), height, width, None, True), 90


def open_page(path, page):
    pdf = path.suffix.lower() == ".pdf"
    if pdf:
        index = str(page + 1)
        raw = subprocess.check_output(
            ["pdftoppm", "-r", "150", "-f", index, "-l", index, "-singlefile", "-png", str(path)]
        )
    else:
        raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        width, height = im.size
    layer = cpu90_pages.text_layer(path, index, width, height, raw) if pdf else None
    return raw, width, height, layer, pdf


def apply_stage(text, previous, stage, categories):
    """Keep provenance for unchanged predictions and assign the refinement tier to new fields."""
    updated = stage(text, previous)
    return {
        (a, b, k): previous.get(
            (a, b, k),
            {
                "type": k,
                "category": categories[k],
                "confidence": 0.8,
            },
        )
        for a, b, k in sorted(updated)
    }


class Detector30b(runtime.Detector):
    bind_columns = False
    align_columns = False

    def spans(self, text, *, document_page=False, ocr=False):
        first = super().spans(text, document_page=document_page, ocr=ocr)
        original = {(a, b, e["type"]): e for a, b, e in first}
        updated, _ = subtypes.resolve(text, original, allowed=self.categories)
        return [
            (
                a,
                b,
                original.get(
                    (a, b, k),
                    {
                        "type": k,
                        "category": self.categories[k],
                        "confidence": 0.8,
                    },
                ),
            )
            for a, b, k in sorted(updated)
        ]

    def text(self, row):
        text = row["text"]
        mapping = {(e["start"], e["end"], e["type"]): e for e in super().text(row)["entities"]}
        for stage in (tables.decide, job_titles.guarded, address_numbers.apply, log_fields.adjust):
            mapping = apply_stage(text, mapping, stage, self.categories)
        return {
            "id": row["id"],
            "entities": [{"start": a, "end": b, **e} for (a, b, _), e in mapping.items()],
        }

    def image(self, path, page):
        entities = self._read_page(open_page(path, page))
        return {"id": path.stem, "page": page, "entities": entities}

    def _read_page(self, original):
        current, angle = horizontal(original)
        raw, width, height, layer, pdf = current
        auto, margin = policy(current)
        entities = []
        for language in ("rus+eng", "eng+rus"):
            if layer:
                (text, aligned), rotation = layer, 0
            else:
                text, aligned, rotation = orientation.read_aligned(
                    raw, width, height, auto, language=language
                )
            boxes = aligned
            if rotation:
                boxes = [orientation.restore(b, rotation, width, height) for b in aligned]
            if len(text) != len(boxes):
                raise ValueError("OCR glyph mapping failed")
            spans = self.spans(text, document_page=pdf, ocr=not layer)
            retry = not layer and language == "rus+eng" and reread.reread(text, spans)
            if pdf:
                spans = page_fields.improve(text, spans, self.categories)
            found = runtime.project(spans, text, boxes, width, height, margin=margin)
            if self.bind_columns and language == "rus+eng":
                from . import columns

                if self.align_columns and rotation:
                    # Group upright glyphs, then compare both rectangles with
                    # projected spans in the current page frame. A PDF may
                    # have its own additional outer rotation below.
                    pairs = [
                        (kind, orientation.restore(label, rotation, width, height),
                         orientation.restore(value, rotation, width, height))
                        for kind, label, value in columns.parts(text, aligned)
                    ]
                else:
                    pairs = columns.parts(text, boxes)
                found = columns.adjust(found, pairs, self.categories, width, height)
            entities = found if language == "rus+eng" else reread.merge(entities, found)
            if not retry:
                break
        if angle:
            for entity in entities:
                entity["bbox"] = list(orientation.restore(entity["bbox"], angle, *original[1:3]))
        return entities


class Detector40a(Detector30b):
    """Use additional explicit field bindings only for the JSONL text track."""

    def text(self, row):
        from . import anchor

        previous = super().text(row)
        spans = {(e["start"], e["end"], e["type"]): e for e in previous["entities"]}
        updated = apply_stage(row["text"], spans, anchor.apply, self.categories)
        return {
            "id": row["id"],
            "entities": [{"start": a, "end": b, **e} for (a, b, _), e in updated.items()],
        }


class Detector41a(Detector40a):
    """Experimental two-column page reader with the original 40a text path."""

    bind_columns = True


class Detector46a(Detector41a):
    """Match columns in OCR reading order before mapping them to page pixels."""

    align_columns = True


class Detector47a(Detector46a):
    """Keep 46a's page reader. Only add high-confidence text spans in gaps."""

    model_sha = "74b8cbe402bf6e5e65eaf131176143761ae200e0a961ee005db3a4874e2da8ec"
    threshold = 0.999

    def __init__(self, *, device="cpu"):
        from .field_head import Head

        self.extra_head = Head(runtime.ARTIFACTS / "field47/mlp.npz", self.model_sha)
        super().__init__(device=device)

    def text(self, row):
        from .field_head import merge, proposals

        answer = super().text(row)
        base = {(e["start"], e["end"], e["type"]) for e in answer["entities"]}
        candidates = proposals(self.extra_head, row["text"], base, extended=True)
        additions = merge(base, candidates, self.threshold) - base
        if additions:
            answer["entities"].extend(
                dict(start=a, end=b, type=k, category=self.categories[k], confidence=0.8)
                for a, b, k in additions
            )
            answer["entities"].sort(key=lambda e: e["start"])
        return answer


class Detector48b(Detector47a):
    """Apply a small continuous correction before the existing page reader."""

    def _read_page(self, original):
        from . import deskew

        aligned, angle = deskew.align(original)
        entities = super()._read_page(aligned)
        if not angle:
            return entities
        result = []
        for entity in entities:
            box = deskew.restore(entity["bbox"], angle, original[1:3], aligned[1:3])
            if box:
                result.append({**entity, "bbox": box})
        return result
