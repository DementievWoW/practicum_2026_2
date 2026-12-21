"""Find vertically paired labels and values by ink baselines without knowing page layout."""

from statistics import median
import re
from .anchor import field
from .structure import valid


def parts(text, boxes):
    words = []
    for m in re.finditer(r"\S+", text):
        cells = [c for c in boxes[m.start() : m.end()] if c]
        if cells:
            x, y, r, b = zip(*cells)
            words.append((min(x), min(y), max(r), max(b), m[0]))
    if len(words) < 4:
        return []
    h = median(b - y for x, y, r, b, s in words)
    if h <= 0:
        return []
    rows = []
    for word in sorted(words, key=lambda v: v[1] + v[3]):
        x, y, r, b, s = word
        if not rows or y + b - rows[-1][0][1] - rows[-1][0][3] > 1.35 * h:
            rows.append([])
        rows[-1].append(word)

    def cell(words):
        x, y, r, b, s = zip(*words)
        return min(x), min(y), max(r), max(b), " ".join(s)

    lines = []
    for row in rows:
        groups = []
        for word in sorted(row):
            if not groups or word[0] - groups[-1][-1][2] > 2.5 * h:
                groups.append([])
            groups[-1].append(word)
        lines.append([cell(g) for g in groups])
    found = []
    paired = False
    for top, bottom in zip(lines, lines[1:]):
        if not (1 <= len(top) == len(bottom) <= 4):
            continue
        row = []
        for (x, y, r, b, label), (a, c, d, e, value) in zip(top, bottom):
            if abs(a - x) > 1.5 * h or not 0.1 * h <= c - b <= 5 * h or ":" in label:
                continue
            k = field(label)
            if k and valid(k, value) and not field(value):
                row.append((k, (x, y, r, b), (a, c, d, e)))
        paired |= len(row) >= 2
        found += row
    return found if paired else []


def overlap(a, b):
    x, y, r, z = a
    u, v, s, t = b
    return max(0, min(r, s) - max(x, u)) * max(0, min(z, t) - max(y, v))


def adjust(before, changes, classes, width, height):
    result = before[:]
    for k, label, box in changes:
        a, c, d, e = box
        if not (0 <= a < d <= width and 0 <= c < e <= height and k in classes):
            continue

        def affected(e):
            x, y, r, b = e["bbox"]
            return max(overlap(e["bbox"], rect) for rect in (box, label)) > 0.7 * (
                r - x
            ) * (b - y)

        remaining = [e for e in result if not affected(e)]
        if any(overlap(e["bbox"], box) for e in remaining):
            continue
        result = remaining
        result.append(dict(bbox=list(box), type=k, category=classes[k], confidence=0.8))
    return result
