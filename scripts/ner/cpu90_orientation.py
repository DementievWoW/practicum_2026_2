"""Conservative OCR fallback for ruled grids and low-confidence rotated scans."""
import io
import re
import subprocess
from xml.etree import ElementTree

import numpy as np
from PIL import Image

import cpu90_reread
import v3_ocr


CONFIDENCE = re.compile(rb"\bx_wconf (\d+)")
TURN = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_270}
MAC = re.compile(r"(?<!\w)(?:[0-9A-FАВСЕ]{2}[:-]){5}[0-9A-FАВСЕ]{2}(?!\w)", re.I)
HEX = str.maketrans("АВСЕавсе", "ABCEabce")
DOMAIN = re.compile(r"(?i)(?:[\w.+-]+@|https?://|www\.)[\w.-]+\. (?=[a-z]{2,12}\b)")
SECRET = re.compile(r"""(?i)\b(?:password|пароль)\b[ \t:=«"']{0,6}(?:\r?\n)?"""
                    r"""([^\s,;"»']{2,48}) ([^\s,;"»']{2,48})""")


def join_fragments(text, boxes):
    """Only OCR whitespace without its own glyph can be dropped."""
    remove = {hit.end()-1 for hit in DOMAIN.finditer(text)}
    for m in SECRET.finditer(text):
        i = m.end(1)
        if (text[i-1] in "!#$_%+@" or text[i+1] in "!#$_%+@") and any(c.isdigit() for c in m[2]):
            remove.add(i)
    if remove:
        retained = [i for i in range(len(text)) if i not in remove or boxes[i] is not None]
        text = "".join(text[i] for i in retained)
        boxes = [boxes[i] for i in retained]
    return MAC.sub(lambda m: m[0].translate(HEX), text), boxes


def restore(box, angle, width, height):
    if box is None or angle == 0:
        return box
    x, y, right, bottom = box
    if angle == 90:
        return width-bottom, x, width-y, right
    if angle == 180:
        return width-right, height-bottom, width-x, height-y
    if angle == 270:
        return y, height-right, bottom, height-x
    raise ValueError("Unsupported rotation")


def recognize(raw, psm, language="rus+eng"):
    ocr = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", language, "--psm", str(psm),
         "-c", "hocr_char_boxes=1", "hocr"],
        input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    words = [int(value) for value in CONFIDENCE.findall(ocr.stdout)]
    text, boxes = v3_ocr._parse_hocr(ocr.stdout.decode("utf-8"))
    return text, boxes, sum(words)/max(1, len(words)), len(words)


def bands(projection, threshold):
    indices = np.flatnonzero(projection >= threshold)
    if not len(indices):
        return []
    return [(g[0], g[-1]+1) for g in np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1)
            if len(g) <= 6]


def erase_grid(im):
    gray = np.asarray(im.convert("L"))
    ink = gray < 145
    horizontal = bands(ink.sum(axis=1), im.width*.50)
    if len(horizontal) < 3:
        return None
    vertical = bands(ink.sum(axis=0), im.height*.30)
    if len(vertical) < 2:
        return None
    # Require aligned corners, so dark letters in long lines alone never form a grid.
    intersections = sum(ink[y:b, x:r].any() for y,b in horizontal for x,r in vertical)
    if intersections < .8 * len(horizontal) * len(vertical):
        return None
    clean = gray.copy()
    for y,b in horizontal:
        clean[max(0,y-1):b+1, :] = 255
    for x,r in vertical:
        clean[:, max(0,x-1):r+1] = 255
    return Image.fromarray(clean)


def alternate(im, language="rus+eng"):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    try:
        return buf.getvalue(), recognize(buf.getvalue(), 6, language)
    except (ValueError, KeyError, ElementTree.ParseError, RuntimeError, subprocess.CalledProcessError):
        return None, ("", [], 0, 0)


def read_aligned(raw, width, height, scan, *, language="rus+eng"):
    """Keep the OCR reading frame and report its CCW rotation from the input."""
    text, boxes, confidence, count = recognize(raw, 3 if scan else 6, language)
    angle = 0
    if min(width, height) >= 450 and count < 10:
        with Image.open(io.BytesIO(raw)) as im:
            clean = erase_grid(im)
        if clean is not None:
            data, (s, rects, score, words) = alternate(clean, language)
            if score >= 60 and words >= count+3:
                raw, text, boxes, confidence, count = data, s, rects, score, words
    if min(width, height) >= 340 and count >= 8 and confidence < 74:
        # Many one-character tokens are typical of a sideways page. Try both orientations.
        short = sum(len(word) <= 2 for word in text.split())
        rotations = (90, 270) if short > count*.70 else ((180,) if confidence < 60 else ())
        with Image.open(io.BytesIO(raw)) as im:
            for rotation in rotations:
                data, (s, rects, score, words) = alternate(im.transpose(TURN[rotation]), language)
                if words >= 4 and score >= max(confidence+16, 76):
                    raw, text, boxes, angle = data, s, rects, rotation
                    break
    text, boxes, _, _ = cpu90_reread.reread(raw, text, boxes)
    text, boxes = join_fragments(text, boxes)
    return text, boxes, angle


def read(raw, width, height, scan, *, language="rus+eng"):
    """Return characters and rectangles in the input image's coordinates."""
    text, boxes, angle = read_aligned(raw, width, height, scan, language=language)
    if angle:
        boxes = [restore(box, angle, width, height) for box in boxes]
    return text, boxes
