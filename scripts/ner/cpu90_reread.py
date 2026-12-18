"""OCR-only repairs. Keep each glyph linked to an original image rectangle."""
import io
import re
import subprocess
from xml.etree import ElementTree

from PIL import Image

import v3_ocr


LATIN = re.compile(r"(?<!\w)(?:IBAN|SWIFT|BIC|CVV2?|CVC2?|PIN|VIN|MAC|IP|PAN)(?!\w)", re.I)
CYR = re.compile(r"[А-Яа-яЁё]")
SUSPECT = re.compile(r"(?<!\w)[A-ZА-ЯЁ]{2,6}[ \t:=-]{1,6}(?:[A-ZА-ЯЁ0-9]{0,3}\d{2,})")


def suspect(line):
    if "@" in line and CYR.search(line.split("@", 1)[1]):
        return True
    prefix = SUSPECT.match(line)
    if not prefix or not CYR.search(prefix[0]):
        return False
    key = re.split(r"[ \t:=-]", prefix[0], maxsplit=1)[0]
    return key not in {"ИНН", "КПП", "БИК", "ОГРН", "СНИЛС", "ПТС", "ЭПТС", "ОСАГО", "ВУ", "ЭСП"}


def replace_line(im, original, rects):
    bounds = v3_ocr._envelope(rects)
    if not bounds:
        return None
    x, y, r, b = bounds
    margin = max(3, (b - y) // 4)
    left, top = max(x-margin, 0), max(y-margin, 0)
    crop = im.crop((left, top, min(r+margin, im.width), min(b+margin, im.height)))
    raw = io.BytesIO()
    crop.save(raw, "PNG")
    run = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "7",
                          "-c", "hocr_char_boxes=1", "hocr"],
                         input=raw.getvalue(), capture_output=True)
    if run.returncode:
        return None
    try:
        text, boxes = v3_ocr._parse_hocr(run.stdout.decode())
    except (ValueError, KeyError, ElementTree.ParseError, RuntimeError):
        return None
    if (not text or len(text) != len(boxes) or "\n" in text
            or any(box is not None and len(box) != 4 for box in boxes)):
        return None
    shifted = [(box[0]+left, box[1]+top, box[2]+left, box[3]+top) if box else None
               for box in boxes]
    if "@" in original:
        email = re.search(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", text)
        if email is None:
            return None
        bounds = v3_ocr._envelope(shifted[email.start():email.end()])
        if bounds is None:
            return None
        indices = [i for i, box in enumerate(rects)
                   if box and bounds[0] <= (box[0]+box[2])/2 <= bounds[2]]
        if not indices or original.index("@") not in indices:
            return None
        a, b = min(indices), max(indices)+1
        return (original[:a] + email[0] + original[b:],
                list(rects[:a]) + shifted[email.start():email.end()] + list(rects[b:]))
    if (not LATIN.match(text) or LATIN.match(original)
            or len(re.findall(r"[А-Яа-яЁё]{2,}", original)) > 1):
        return None
    return text, shifted


def reread(raw, text, boxes, limit=4):
    chunks, coords, attempted, changed = [], [], 0, 0
    image = None
    for hit in re.finditer(r"[^\n]+|\n", text):
        s = hit[0]
        rects = boxes[hit.start():hit.end()]
        if attempted < limit and suspect(s):
            attempted += 1
            if image is None:
                image = Image.open(io.BytesIO(raw))
            new = replace_line(image, s, rects)
            if new is not None:
                s, rects = new
                changed += 1
        chunks.append(s)
        coords.extend(rects)
    return "".join(chunks), coords, attempted, changed
