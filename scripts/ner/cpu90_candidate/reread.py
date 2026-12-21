"""Pure page policy. Input consists exclusively of OCR and detector results."""

import re

SUSPECT = re.compile(r"[A-Za-z@]|(?<!\d)\d{3,4}(?!\d)")


def reread(ocr, spans):
    # Skip already recognized values. Keep their context, including field names.
    chars = list(ocr)
    for start, end, _ in spans:
        chars[start:end] = " " * (end - start)
    return bool(SUSPECT.search("".join(chars)))


def intersects(a, b):
    x, y, r, d = a
    u, v, s, t = b
    return max(x, u) < min(r, s) and max(y, v) < min(d, t)


def merge(primary, secondary):
    result = list(primary)
    for p in secondary:
        if not any(intersects(p["bbox"], q["bbox"]) for q in result):
            result.append(p)
    return result
