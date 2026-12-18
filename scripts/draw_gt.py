"""Рисует эталонные bbox из imgs_labels.jsonl поверх рендеров страниц (150 DPI).

    python -I scripts/draw_gt.py extracted/example_dataset/public/labels/imgs_labels.jsonl work/renders
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

labels, renders = Path(sys.argv[1]), Path(sys.argv[2])
for line in labels.read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    src = renders / f"{d['id']}-{d['page'] + 1}.png"
    im = Image.open(src).convert("RGB")
    dr = ImageDraw.Draw(im)
    for e in d["entities"]:
        x1, y1, x2, y2 = e["bbox"]
        dr.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
        dr.text((x1, max(0, y1 - 11)), e["type"], fill=(0, 0, 255))
    out = renders / f"{d['id']}-{d['page'] + 1}_gt.png"
    im.save(out)
    print(out, im.size)
