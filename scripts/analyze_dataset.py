"""Разведочный анализ example_dataset: классы, границы, качество разметки.

    python -I scripts/analyze_dataset.py extracted/example_dataset/public extracted/docs/classes.md
"""
import collections
import json
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
classes_md = Path(sys.argv[2]).read_text(encoding="utf-8")

# --- классы из classes.md
CLASSES = {}
for m in re.finditer(r"\(`([^`]+)`\)\s*\|[^|]*\|[^|]*\|\s*([^|]+?)\s*\|", classes_md):
    CLASSES[m.group(1)] = m.group(2)
print(f"classes.md: {len(CLASSES)} классов")

texts = {}
for line in (root / "input/text_input.jsonl").read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    texts[d["id"]] = d["text"]
labels = {}
for line in (root / "labels/text_labels.jsonl").read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    labels[d["id"]] = d["entities"]

print(f"\n=== ТЕКСТ: {len(texts)} документов, {len(labels)} с разметкой")
print("id совпадают:", set(texts) == set(labels))
lens = [len(t) for t in texts.values()]
print(f"длина: min={min(lens)} median={statistics.median(lens):.0f} max={max(lens)} sum={sum(lens)}")
print("с \\r\\n:", sum("\r\n" in t for t in texts.values()),
      "| не-BMP символы (эмодзи):", sum(any(ord(c) > 0xFFFF for c in t) for t in texts.values()))
empty = sum(1 for v in labels.values() if not v)
print(f"документов без сущностей: {empty}")

cnt = collections.Counter()
docs_per_class = collections.defaultdict(set)
mismatch, bad_cat, unknown, overlaps = [], [], [], []
lens_by_cls = collections.defaultdict(list)
for doc_id, ents in labels.items():
    t = texts[doc_id]
    for e in ents:
        cnt[e["type"]] += 1
        docs_per_class[e["type"]].add(doc_id)
        lens_by_cls[e["type"]].append(e["end"] - e["start"])
        if t[e["start"]:e["end"]] != e.get("text"):
            mismatch.append((doc_id, e, t[e["start"]:e["end"]]))
        if e["type"] not in CLASSES:
            unknown.append((doc_id, e["type"]))
        elif CLASSES[e["type"]] != e["category"]:
            bad_cat.append((doc_id, e["type"], e["category"]))
    s = sorted(ents, key=lambda e: e["start"])
    for a, b in zip(s, s[1:]):
        if b["start"] < a["end"]:
            overlaps.append((doc_id, a["type"], a["text"], b["type"], b["text"]))

print(f"всего сущностей: {sum(cnt.values())}, классов встретилось: {len(cnt)} из {len(CLASSES)}")
print(f"text[start:end] != text-поле: {len(mismatch)}; неизвестных классов: {len(unknown)}; "
      f"неверная category: {len(bad_cat)}; пересечений: {len(overlaps)}")
for x in mismatch[:5]:
    print("  MISMATCH", x)
for x in overlaps[:5]:
    print("  OVERLAP", x)
print("\nкласс | сущностей | документов | медиана длины")
for c, n in cnt.most_common():
    print(f"  {c:28s} {n:4d} {len(docs_per_class[c]):4d} {statistics.median(lens_by_cls[c]):6.0f}")
print("\nНЕТ в text-примере:", sorted(set(CLASSES) - set(cnt)))

# --- примеры по каждому классу
print("\n=== примеры значений (до 4 на класс)")
ex = collections.defaultdict(list)
for doc_id, ents in labels.items():
    for e in ents:
        if len(ex[e["type"]]) < 4:
            ex[e["type"]].append(e["text"])
for c in sorted(ex):
    print(f"  {c}: {ex[c]}")

# --- изображения
print("\n=== ИЗОБРАЖЕНИЯ")
icnt = collections.Counter()
for line in (root / "labels/imgs_labels.jsonl").read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    print(f"  {d['id']} page={d['page']} {d['width']}x{d['height']} сущностей={len(d['entities'])}")
    for e in d["entities"]:
        icnt[e["type"]] += 1
        if e["type"] not in CLASSES or CLASSES[e["type"]] != e["category"]:
            print("   BAD", e)
print("  классы:", dict(icnt.most_common()))
print("  входные файлы:", sorted(p.name for p in (root / "input").rglob("*") if p.is_file()))
