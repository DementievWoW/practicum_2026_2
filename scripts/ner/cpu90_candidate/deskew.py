"""Correct the common tilt of printed lines before quarter-turn OCR."""
import io
import math

import numpy as np
from PIL import Image


# Very small rotations resample glyphs for little benefit and can change
# which PDF margin policy is selected. Keep the original OCR in this band.
MIN_CORRECTION = 1.5


def correction(image):
    """Return a CCW correction in degrees, or zero when there is no clear peak."""
    gray = image.convert("L")
    gray.thumbnail((900, 900), Image.Resampling.BILINEAR)
    if min(gray.size) < 120:
        return 0.0
    ink = np.asarray(gray) < 155
    if ink.sum() < 350 or ink.mean() > 0.30:
        return 0.0
    y, x = np.nonzero(ink)
    step = math.ceil(len(x) / 16000)
    x = x[::step].astype(float) - gray.width / 2
    y = y[::step].astype(float) - gray.height / 2
    radius = math.ceil(math.hypot(*gray.size) / 2) + 2

    def concentration(projection):
        counts = np.bincount(np.rint(radius + projection).astype(np.int32))
        # Smooth bin boundaries to avoid favoring the unrotated pixel grid.
        smoothed = np.convolve(counts, [1., 2., 1.])
        return float(smoothed @ smoothed)

    def score(angle):
        rad = math.radians(angle)
        c, s = math.cos(rad), math.sin(rad)
        # For a sideways document the lines are vertical. Leave any
        # remaining quarter-turn or upside-down decision to the reader.
        return max(concentration(y*c - x*s), concentration(x*c + y*s))

    scores = {a: score(a) for a in range(-16, 17)}
    peak = max(scores, key=scores.get)
    if abs(peak) == 16 or scores[peak] < scores[0] * 1.08:
        return 0.0
    fine = [peak + i / 8 for i in range(-7, 8)]
    best = max(fine, key=score)
    return best if 0.75 <= abs(best) <= 15 else 0.0


def align(page):
    raw, width, height, layer, pdf = page
    if layer or min(width, height) < 340:
        return page, 0.0
    with Image.open(io.BytesIO(raw)) as im:
        if im.mode in ("RGBA", "LA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            im = Image.new("RGB", im.size, "white")
            im.paste(rgba, mask=rgba.getchannel("A"))
        angle = correction(im)
        if abs(angle) < MIN_CORRECTION:
            return page, 0.0
        corrected = im.convert("RGB").rotate(
            angle, Image.Resampling.BICUBIC, expand=True, fillcolor="white"
        )
    buf = io.BytesIO()
    corrected.save(buf, "PNG", compress_level=1)
    return (buf.getvalue(), *corrected.size, None, pdf), angle


def restore(box, angle, source, aligned):
    """Map all four edges of the final field, after restoring any 90° turns."""
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        return None
    w, h = source
    aw, ah = aligned
    rad = math.radians(angle)
    c, s = math.cos(rad), math.sin(rad)
    points = [
        (w/2 + c*(x-aw/2) - s*(y-ah/2), h/2 + s*(x-aw/2) + c*(y-ah/2))
        for x in box[0::2] for y in box[1::2]
    ]
    xs, ys = zip(*points)
    x, y = max(0, round(min(xs))), max(0, round(min(ys)))
    right, bottom = min(w, round(max(xs))), min(h, round(max(ys)))
    return [x, y, right, bottom] if x < right and y < bottom else None
