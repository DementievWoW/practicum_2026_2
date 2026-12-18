"""Verify paired supervision and export one representative per normalized text."""

import json
from collections import Counter, defaultdict

import dual_label as dl
from synthetic56 import OUT, PREVIOUS, norm


def build():
    groups = defaultdict(list)
    labels = dl.extended_schema()
    ids = set()
    counts = Counter()
    for folder in (PREVIOUS, OUT):
        dl.OUT = folder
        parts = json.loads((folder / "manifest.json").read_text())
        if folder == OUT:
            parts += json.loads((folder / "supplement.json").read_text())
        for m in parts:
            texts = dl.packet(m)
            a, b = (
                dl.answers(m, role, texts, list(labels)) for role in ("luna", "sol")
            )
            if (
                not texts.keys()
                == a.keys()
                == b.keys()
                == set(range(1, len(m["refs"]) + 1))
            ):
                raise ValueError(m["batch"])
            for i, (src, n, lang) in enumerate(m["refs"], 1):
                key = f"{src}:{n}"
                if key in ids or "invalid" in a[i] or "invalid" in b[i]:
                    raise ValueError(key)
                ids.add(key)
                text = texts[i]
                h = dl.digest(norm(text))
                if folder == OUT and h in groups:
                    raise ValueError("New duplicate: " + key)
                same = a[i] == b[i] and not a[i]["review"]
                counts[folder.name] += 1
                groups[h].append(
                    (
                        key,
                        folder.name,
                        m["batch"],
                        i,
                        lang,
                        text,
                        a[i]["entities"] if same else None,
                    )
                )
    if len(groups) != 100000:
        raise ValueError(len(groups))
    rows = []
    index = []
    classes = Counter()
    categories = Counter()
    for h, group in groups.items():
        key, version, batch, i, lang, text, entities = group[0]
        # Do not silently select the easiest representative of an ambiguous group.
        if len(group) > 1:
            counts["duplicate_groups"] += 1
            entities = None
        counts[lang] += 1
        index.append(
            dl.encode(
                {
                    "id": key,
                    "normalized_sha256": h,
                    "sources": [r[:5] for r in group],
                    "accepted": entities is not None,
                }
            )
        )
        if entities is None:
            continue
        for e in entities:
            e["category"] = labels[e["type"]]["category"]
            classes[e["type"]] += 1
            categories[e["category"]] += 1
        counts["accepted_" + lang] += 1
        counts["empty"] += not entities
        rows.append(
            dl.encode(
                {
                    "id": key,
                    "source": version,
                    "batch": batch,
                    "index": i,
                    "language": lang,
                    "text": text,
                    "entities": entities,
                }
            )
        )
    counts.update(
        unique=len(groups),
        accepted=len(rows),
        held=len(groups) - len(rows),
        spans=sum(classes.values()),
        labels=len(classes),
    )
    for name, data in [("index100k", index), ("strict", rows)]:
        dl.publish(OUT / f"{name}.jsonl", "\n".join(data) + "\n")
    dl.publish(
        OUT / "verified.json",
        dl.encode({"counts": counts, "classes": classes, "groups": categories}),
    )
    print(counts, categories)


if __name__ == "__main__":
    build()
