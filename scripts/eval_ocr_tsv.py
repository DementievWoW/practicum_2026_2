"""Сверка OCR (Tesseract TSV) с эталонными рамками сущностей одной страницы.

Для каждой эталонной сущности берём распознанные слова, которые больше чем наполовину
лежат внутри её рамки, и считаем:
  - IoU общей рамки этих слов с эталоном (насколько хватит координат слов);
  - похожесть распознанного текста на эталонный (насколько хватит качества распознавания).

    python -I scripts/eval_ocr_tsv.py <ocr.tsv> <imgs_labels.jsonl> <doc_id> [page] [--calibrate]

--calibrate: рамку слова растягиваем по вертикали до рамки его строки (эталон на сканах
размечен по высоте строки) и отрезаем хвостовую пунктуацию «,.;:» пропорционально числу символов.
"""
import csv
import difflib
import json
import re
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
calibrate = "--calibrate" in sys.argv
tsv, labels, doc_id = Path(args[0]), Path(args[1]), args[2]
page = int(args[3]) if len(args) > 3 else 0

words, lines = [], {}
with open(tsv, encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
for r in rows:
    key = (int(r["block_num"]), int(r["par_num"]), int(r["line_num"]))
    x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
    if r["level"] == "4":
        lines[key] = (y, y + h)
for r in rows:
    if r["level"] == "5" and r["text"].strip():
        key = (int(r["block_num"]), int(r["par_num"]), int(r["line_num"]))
        x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
        text = r["text"]
        x2, y1, y2 = x + w, y, y + h
        if calibrate:
            y1, y2 = lines.get(key, (y1, y2))
            tail = len(text) - len(text.rstrip(",.;:"))
            if tail and len(text) > tail:
                x2 -= round(w * tail / len(text))
                text = text[:len(text) - tail]
        words.append(((x, y1, x2, y2), text, float(r["conf"]), key + (int(r["word_num"]),)))

gt = next(json.loads(l) for l in labels.read_text(encoding="utf-8").splitlines()
          if json.loads(l)["id"] == doc_id and json.loads(l)["page"] == page)


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def norm(s):
    return re.sub(r"[\W_]+", "", s.lower())


hits, ious, sims = 0, [], []
print(f"{'класс':14s} {'IoU':>5s} {'текст':>5s}  эталон -> распознано")
for e in gt["entities"]:
    g = e["bbox"]
    inside = sorted((w for w in words if area(w[0]) and inter(w[0], g) / area(w[0]) > 0.5), key=lambda w: w[3])
    if inside:
        u = (min(w[0][0] for w in inside), min(w[0][1] for w in inside),
             max(w[0][2] for w in inside), max(w[0][3] for w in inside))
        i = inter(u, g)
        iou = i / (area(u) + area(g) - i)
        txt = " ".join(w[1] for w in inside)
    else:
        iou, txt = 0.0, ""
    sim = difflib.SequenceMatcher(None, norm(e["text"]), norm(txt)).ratio()
    hits += iou >= 0.5
    ious.append(iou)
    sims.append(sim)
    print(f"{e['type']:14s} {iou:5.2f} {sim:5.2f}  {e['text']!r} -> {txt!r}")

n = len(gt["entities"])
print(f"\nсущностей {n}: IoU>=0.5 у {hits} ({hits / n:.0%}), средний IoU {sum(ious) / n:.2f}; "
      f"текст совпал точно у {sum(s == 1 for s in sims)}, похожесть>=0.8 у {sum(s >= 0.8 for s in sims)}")
print(f"слов распознано: {len(words)}, средняя уверенность {sum(w[2] for w in words) / max(1, len(words)):.1f}")
