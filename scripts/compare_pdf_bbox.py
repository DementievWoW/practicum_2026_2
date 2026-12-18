"""Сравнивает эталонные bbox с координатами слов из текстового слоя PDF (pdftotext -bbox).

    python -I scripts/compare_pdf_bbox.py <pdf> <imgs_labels.jsonl>
"""
import html
import json
import re
import subprocess
import sys
from pathlib import Path

pdf, labels = Path(sys.argv[1]), Path(sys.argv[2])
K = 150 / 72
xml = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
words = [(float(a) * K, float(b) * K, float(c) * K, float(d) * K, html.unescape(w))
         for a, b, c, d, w in re.findall(
             r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>', xml)]
print(f"слов в текстовом слое: {len(words)}")


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


for line in labels.read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    if d["id"] != pdf.stem:
        continue
    for e in d["entities"]:
        gx1, gy1, gx2, gy2 = e["bbox"]
        # слова, центр которых внутри эталонной рамки
        inside = [w for w in words if gx1 - 3 <= (w[0] + w[2]) / 2 <= gx2 + 3 and gy1 - 3 <= (w[1] + w[3]) / 2 <= gy2 + 3]
        if not inside:
            print(f"  {e['type']:14s} {e['text']!r}: слов не найдено")
            continue
        u = (min(w[0] for w in inside), min(w[1] for w in inside), max(w[2] for w in inside), max(w[3] for w in inside))
        print(f"  {e['type']:14s} {e['text'][:34]!r:38s} GT={e['bbox']} words=[{u[0]:.0f},{u[1]:.0f},{u[2]:.0f},{u[3]:.0f}] "
              f"IoU={iou(e['bbox'], u):.2f} | {' '.join(w[4] for w in inside)[:50]!r}")
