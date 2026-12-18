"""Package only synthetic training tensors for the width experiment."""

import json
import re

import numpy as np
import paired_v3_train as paired
import torch

OUT = paired.C200.parent / "micro"
CUES = {
    "ИМЯ": r"\b(?:имя|зовут|given name|first name)\b",
    "ФАМИЛИЯ": r"\b(?:фамилия|surname|last name)\b",
    "ДАТА_РОЖДЕНИЯ": r"\b(?:дата рождения|родил\w*|born|birth date|date of birth)\b",
    "ГОРОД": r"\b(?:город|city)\b",
    "УЛИЦА": r"\b(?:улица|street)\b",
    "ДОЛЖНОСТЬ": r"\b(?:должность|position|job title)\b",
    "ЗАРПЛАТА": r"\b(?:зарплата|оклад|salary)\b",
    "EMAIL": r"\b(?:почта|email|e-mail)\b",
    "ТЕЛЕФОН": r"\b(?:телефон|phone|mobile)\b",
    "ЛОГИН": r"\b(?:логин|login|username)\b",
}


def pointer_targets(row, offsets):
    # Weak supervision: point to the last explicit matching cue in the same clause.
    y = torch.full((len(offsets),), -100, dtype=torch.int16)
    for e in row["entities"]:
        if e["type"] not in CUES:
            continue
        a = e["start"]
        prefix = row["text"][:a]
        left = max(
            a - 55, prefix.rfind("\n") + 1, prefix.rfind(";") + 1, prefix.rfind(".") + 1
        )
        matches = list(re.finditer(CUES[e["type"]], prefix[left:], re.IGNORECASE))
        if not matches:
            continue
        cue = left + matches[-1].start()
        target = next((i for i, (l, r) in enumerate(offsets) if l <= cue < r), None)
        start = next((i for i, (l, r) in enumerate(offsets) if l <= a < r), None)
        if target is not None and start is not None and target < start:
            y[start] = target
    return y


def main():
    torch.set_num_threads(1)
    src = paired.C200 / "train.jsonl"
    assert paired.file_hash(src) == paired.TRAIN_SHA
    labels = json.loads((paired.C200 / "manifest.json").read_text())["labels"]
    with src.open() as stream:
        rows, strata = paired.select(map(json.loads, stream), 12288, 42)
    items = []
    for row in rows:
        example = paired.item(row, labels)
        # A fixed-width list of lexical feature IDs and packed binary algorithm evidence.
        hints = example["evidence"].numpy()
        items.append(
            (
                example["ids"].short(),
                torch.from_numpy(np.packbits(hints, axis=1, bitorder="little")),
                example["y"].short(),
                pointer_targets(row, example["offsets"]),
            )
        )
    items.sort(key=lambda t: len(t[0]))
    data = {
        "lengths": torch.tensor([len(t[0]) for t in items]),
        "features": [torch.cat(col) for col in zip(*items, strict=True)],
    }
    OUT.mkdir(exist_ok=True)
    path = OUT / "train.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.save(data, path)
    stats = {
        "sha256": paired.file_hash(path),
        "labels": labels,
        "source": paired.TRAIN_SHA,
        "rows": len(rows),
        "ids_sha": paired.digest(paired.packed(sorted(r["id"] for r in rows))),
        "strata": strata,
        "tokens": len(data["features"][0]),
        "weak_pointers": int((data["features"][3] >= 0).sum()),
    }
    (OUT / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(stats["rows"], stats["tokens"], stats["weak_pointers"], stats["sha256"])


if __name__ == "__main__":
    main()
