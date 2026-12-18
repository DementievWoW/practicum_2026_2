"""Строит два «идеальных» предсказания для текста и одно для изображений:

  oracle_gt/      - эталон как есть (санити-чек оценщика, должно быть 1.0)
  oracle_fixed/   - что выдал бы безошибочный детектор на РЕАЛЬНОМ входном тексте:
                    смещения пересчитаны с учётом вставок «fake.» после «@»

    python -I scripts/make_oracles.py extracted/example_dataset/public extracted/docs/classes.md work
"""
import json
import re
import sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[3])
texts = {json.loads(l)["id"]: json.loads(l)["text"]
         for l in (root / "input/text_input.jsonl").read_text(encoding="utf-8").splitlines()}
labels = [json.loads(l) for l in (root / "labels/text_labels.jsonl").read_text(encoding="utf-8").splitlines()]
imgs = [json.loads(l) for l in (root / "labels/imgs_labels.jsonl").read_text(encoding="utf-8").splitlines()]
INS = "fake."


def ent(e, s, t):
    return {"start": s, "end": t, "type": e["type"], "category": e["category"], "confidence": 1.0}


def write(name, text_rows):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "text_pred.jsonl", "w", encoding="utf-8") as f:
        for r in text_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(d / "img_pred.jsonl", "w", encoding="utf-8") as f:
        for r in imgs:
            f.write(json.dumps({"id": r["id"], "page": r["page"], "entities": [
                {"bbox": e["bbox"], "type": e["type"], "category": e["category"], "confidence": 1.0}
                for e in r["entities"]]}, ensure_ascii=False) + "\n")


write("oracle_gt", [{"id": r["id"], "entities": [ent(e, e["start"], e["end"]) for e in r["entities"]]} for r in labels])

rows, bad = [], 0
for r in labels:
    t = texts[r["id"]]
    # позиции вставок в координатах исходного (до вставки) текста
    ins_orig, removed = [], 0
    for m in re.finditer(re.escape("@" + INS), t):
        ins_orig.append(m.start() + 1 - removed)
        removed += len(INS)
    orig = re.sub(re.escape("@" + INS), "@", t)
    ents = []
    for e in r["entities"]:
        assert orig[e["start"]:e["end"]] == e["text"], (r["id"], e)
        s = e["start"] + len(INS) * sum(p <= e["start"] for p in ins_orig)
        en = e["end"] + len(INS) * sum(p < e["end"] for p in ins_orig)
        ents.append(ent(e, s, en))
    rows.append({"id": r["id"], "entities": ents})
write("oracle_fixed", rows)
print("ok: восстановленный исходный текст совпал с полем text у всех сущностей")
