"""Разбор расхождений text[start:end] и поля text в text_labels.jsonl.

    python -I scripts/check_mismatch.py extracted/example_dataset/public
"""
import collections
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
texts = {json.loads(l)["id"]: json.loads(l)["text"]
         for l in (root / "input/text_input.jsonl").read_text(encoding="utf-8").splitlines()}
labels = {json.loads(l)["id"]: json.loads(l)["entities"]
          for l in (root / "labels/text_labels.jsonl").read_text(encoding="utf-8").splitlines()}

by_doc = collections.defaultdict(list)
for doc_id, ents in labels.items():
    t = texts[doc_id]
    for e in ents:
        if t[e["start"]:e["end"]] != e["text"]:
            # где это значение реально лежит в тексте и на сколько сдвиг
            pos = t.find(e["text"], max(0, e["start"] - 50))
            shift = pos - e["start"] if pos >= 0 else None
            by_doc[doc_id].append((e["type"], e["text"], t[e["start"]:e["end"]], shift))

print(f"документов с расхождениями: {len(by_doc)}")
for doc_id, items in by_doc.items():
    print(f"\n## {doc_id}: {len(items)} шт.")
    for it in items:
        print("  ", it)
    t = texts[doc_id]
    i = t.find("fake.")
    while i != -1:
        print("   'fake.' в тексте:", repr(t[max(0, i - 25):i + 25]))
        i = t.find("fake.", i + 1)

print("\n'fake.' во входных текстах всего:", sum(t.count("fake.") for t in texts.values()),
      "в документах:", sum("fake." in t for t in texts.values()))
print("'fake.' в разметке:", sum("fake." in e["text"] for es in labels.values() for e in es))
