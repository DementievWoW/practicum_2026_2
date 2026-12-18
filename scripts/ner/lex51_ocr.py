"""Deterministic, text-only OCR noise for the lexical NER probe."""

import itertools
import random
import re

# Visual lookalikes, not transliteration. Unicode escapes identify the two scripts.
_LATIN = "ABCEHKMOPTXYaceopxy"
_CYRILLIC = ("\u0410\u0412\u0421\u0415\u041d\u041a\u041c\u041e\u0420\u0422\u0425\u0423"
             "\u0430\u0441\u0435\u043e\u0440\u0445\u0443")
_LOOKALIKES = dict(zip(_CYRILLIC + _LATIN, _LATIN + _CYRILLIC))
_DIGIT_CONFUSIONS = {
    "0": "O\u041e", "O": "0", "\u041e": "0", "o": "0", "\u043e": "0",
    "1": "Il", "I": "1l", "l": "1I", "3": "\u0417", "\u0417": "3",
    "8": "B\u0412", "B": "8", "\u0412": "8",
}
_UNITS = re.compile(r"\s+|.", re.DOTALL)


def _edits(text, boundaries, starts):
    rng = random.Random("lex51-ocr-v1:" + text)
    edits, fallback = [], []
    for left, right in itertools.pairwise(boundaries):
        # Matching separately in each region prevents whitespace runs from
        # swallowing a gold boundary, even for nested or overlapping spans.
        for match in _UNITS.finditer(text, left, right):
            start, end = match.span()
            old = match[0]
            if old.isspace():
                options = [" ", "  ", "\n", "\t"]
                # Retain at least one character at a span start, even for
                # whitespace-only gold spans.
                if (start not in starts and start > 0 and end < len(text)
                        and text[start - 1].isalnum() and text[end].isalnum()):
                    options.append("")  # lost gap between words or digits
                options = [option for option in options if option != old]
                fallback.append((start, end, "spacing", options))
                if rng.random() < 0.35:
                    edits.append((start, end, "spacing", rng.choice(options)))
                continue

            options = _LOOKALIKES.get(old, "") + _DIGIT_CONFUSIONS.get(old, "")
            if options:
                fallback.append((start, end, "glyph", options))
                if rng.random() < 0.20:
                    edits.append((start, end, "glyph", rng.choice(options)))
                    continue
            if end < right and old.isalnum() and text[end].isalnum() and rng.random() < 0.025:
                edits.append((start, end, "split", old + rng.choice((" ", "\n"))))

    if not edits and fallback:
        start, end, kind, options = rng.choice(fallback)
        edits.append((start, end, kind, rng.choice(options)))
    return edits


def corrupt(rows):
    """Return a list of noisy copies of NER row mappings, without I/O.

    Each row needs ``text`` and may have ``entities`` with nonempty, half-open
    Python string offsets. Invalid spans raise ValueError. Row and entity
    metadata are shallow-copied; an existing entity ``value`` is refreshed.
    Rows with no entities key keep it absent.

    ``ocr_edits`` is a source-ordered list of records with ``kind``, clean
    ``start``/``end``, noisy ``new_start``/``new_end``, and ``before``/``after``.
    The list can be empty for text without a selected or eligible edit. Use it
    for auditing, not as model input: it includes clean source fragments.
    """
    result = []
    for row in rows:
        text = row["text"]
        entities = row.get("entities", ())
        starts = set()
        ends = set()
        for entity in entities:
            start, end = entity["start"], entity["end"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise ValueError("entities must have nonempty, in-range integer offsets")
            starts.add(start)
            ends.add(end)
        boundaries = sorted(starts | ends | {0, len(text)})

        pieces, notes = [], []
        cursor = delta = 0
        for start, end, kind, after in _edits(text, boundaries, starts):
            new_start = start + delta
            new_end = new_start + len(after)
            pieces.extend((text[cursor:start], after))
            notes.append({"kind": kind, "start": start, "end": end, "new_start": new_start,
                              "new_end": new_end, "before": text[start:end], "after": after})
            cursor, delta = end, new_end - end
        pieces.append(text[cursor:])
        noisy = "".join(pieces)

        offsets = {}
        done = iter(notes)
        edit = next(done, None)
        delta = 0
        for boundary in boundaries:
            while edit is not None and edit["end"] <= boundary:
                delta = edit["new_end"] - edit["end"]
                edit = next(done, None)
            offsets[boundary] = boundary + delta

        output = dict(row, text=noisy, ocr_edits=notes)
        if "entities" in row:
            output["entities"] = []
            for entity in entities:
                start, end = offsets[entity["start"]], offsets[entity["end"]]
                item = dict(entity, start=start, end=end)
                if "value" in item:
                    item["value"] = noisy[start:end]
                output["entities"].append(item)
        result.append(output)
    return result
