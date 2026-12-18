"""Sparse CPU linear-chain CRF trained only on <data>/train.jsonl."""

from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import lex_features
import pycrfsuite

LABELS_PATH = Path(__file__).resolve().parents[2] / "experiments/ner/dual-v3/labels.json"
LABEL_COUNTS = (51, 70)
FORMAT = 1
_DIGIT = re.compile(r"\d")
Span = tuple[int, int, str]


def _inventory(count: int) -> list[str]:
    if count not in LABEL_COUNTS:
        raise ValueError(f"labels must be one of {LABEL_COUNTS}")
    values = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    labels = [values[str(i)] for i in range(1, count + 1)]
    if len(set(labels)) != count:
        raise ValueError("Duplicate labels in inventory")
    return labels


def _kind(char: str) -> str:
    if char.isdecimal():
        return "0"
    if char.isupper():
        return "X"
    if char.islower():
        return "x"
    if char.isalpha():
        return "a"
    return char


def _features(text: str) -> tuple[list[tuple[int, int]], list[list[str]]]:
    offsets, lexical, _ = lex_features.encode(text, stage=6)
    if offsets == [(0, 0)]:
        return [], []
    raw = [text[start:end] for start, end in offsets]
    words = [_DIGIT.sub("0", token.lower().replace("\u0451", "\u0435"))[:24] for token in raw]
    shapes = ["".join(kind * min(3, sum(1 for _ in run))
                      for kind, run in groupby(map(_kind, token[:32]))) for token in raw]
    rows = []
    field = None
    field_end = 0
    for i, cats in enumerate(lexical):
        attrs = ["bias", f"w={words[i]}", f"s={shapes[i]}"]
        # Column 0 is a hash of the same word; the remaining columns are categorical.
        attrs.extend(f"l{j}={value}" for j, value in enumerate(cats[1:], 1) if value)
        for delta in (-2, -1, 1, 2):
            j = i + delta
            if 0 <= j < len(words):
                attrs.append(f"w{delta}={words[j]}")
                if abs(delta) == 1:
                    attrs.append(f"s{delta}={shapes[j]}")
        if i == 0:
            attrs.append("BOS")
        if i == len(words) - 1:
            attrs.append("EOS")
        if cats[4] == 5 or raw[i] in {";", "|"}:
            field = None
        if i >= 2 and raw[i - 1] in {":", "="} and raw[i - 2].isalpha() and cats[4] != 5:
            field, field_end = words[i - 2], i + 8
        if field is not None and i < field_end:
            attrs.append(f"field={field}")
        # CRFsuite's native dictionary uses C strings.
        rows.append([attr.replace("\0", "\\0") for attr in attrs])
    return offsets, rows


def _targets(offsets, entities, ids, text_len, stats):
    starts = [start for start, _ in offsets]
    ends = [end for _, end in offsets]
    tags = ["O"] * len(offsets)
    seen = set()
    for entity in entities:
        label = entity["type"]
        if label not in ids:
            stats["excluded_entities"] += 1
            continue
        start, end = entity["start"], entity["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= text_len:
            raise ValueError(f"invalid entity offsets [{start}, {end})")
        if (start, end, label) in seen:
            stats["duplicate_entities"] += 1
            continue
        seen.add((start, end, label))
        first, stop = bisect_right(ends, start), bisect_left(starts, end)
        if first >= stop:
            raise ValueError(f"entity [{start}, {end}) has no tokens")
        if any(tag != "O" for tag in tags[first:stop]):
            raise ValueError(f"entity [{start}, {end}) shares tokens with another selected entity")
        if starts[first] != start or ends[stop - 1] != end:
            stats["boundary_adjusted_entities"] += 1
        idx = ids[label]
        tags[first:stop] = [f"B{idx}"] + [f"I{idx}"] * (stop - first - 1)
        stats["selected_entities"] += 1
    return tags


def _decode(offsets, tags, names: dict[str, str]) -> set[Span]:
    spans = set()
    active = None
    for (start, end), tag in zip(offsets, tags, strict=True):
        label = names.get(tag[1:])
        if active is not None and not (tag.startswith("I") and label == active[2]):
            spans.add(active)
            active = None
        if label is not None:
            active = (active[0] if active else start, end, label)
    if active is not None:
        spans.add(active)
    return spans


def train(data: Path, out: Path, labels: int, max_iterations: int = 35) -> dict:
    """Ingest JSONL one document at a time; CRFsuite retains the sparse native dataset."""
    inventory = _inventory(labels)
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    source = data / "train.jsonl"
    ids = {label: i for i, label in enumerate(inventory, 1)}
    params = {
        "feature.minfreq": 2.0,
        "feature.possible_states": False,
        "feature.possible_transitions": False,
        "c1": 0.1,
        "c2": 1.0,
        "max_iterations": max_iterations,
    }
    trainer = pycrfsuite.Trainer(algorithm="lbfgs", params=params, verbose=True)
    stats = Counter(dict.fromkeys(("rows", "sequences", "tokens", "empty_rows", "selected_entities",
                                   "excluded_entities", "duplicate_entities", "boundary_adjusted_entities"), 0))
    digest = sha256()
    started = perf_counter()
    with source.open("rb") as stream:
        for line_num, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                text, entities = record["text"], record["entities"]
                if not isinstance(text, str) or not isinstance(entities, list):
                    raise ValueError("expected string text and list entities")
                offsets, rows = _features(text)
                tags = _targets(offsets, entities, ids, len(text), stats)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{source}:{line_num}: {exc}") from exc
            stats["rows"] += 1
            if rows:
                trainer.append(rows, tags)
                stats["sequences"] += 1
                stats["tokens"] += len(tags)
            else:
                stats["empty_rows"] += 1
            if stats["rows"] % 10000 == 0:
                print(f"Loaded {stats['rows']:,} rows / {stats['tokens']:,} tokens", flush=True)
    if not stats["selected_entities"]:
        raise ValueError(f"No usable training entities for the {labels}-label inventory in {source}")
    print(f"Training {labels}-label CRF: {dict(stats)}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".crf-{labels}-", dir=out) as tmp:
        model = Path(tmp) / f"model-{labels}.crfsuite"
        metadata = Path(tmp) / f"metadata-{labels}.json"
        trainer.train(str(model))
        del trainer
        meta = {"format": FORMAT, "labels": inventory, "algorithm": "lbfgs", "params": params,
                "train_sha256": digest.hexdigest(), "train": dict(stats),
                "seconds": round(perf_counter() - started, 3), "model_bytes": model.stat().st_size}
        metadata.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        model.replace(out / model.name)
        metadata.replace(out / metadata.name)
    return meta


def load(out: Path, labels: int) -> Callable[[str], set[Span]]:
    """Load one compact model; the returned predictor uses Python character offsets."""
    if labels not in LABEL_COUNTS:
        raise ValueError(f"labels must be one of {LABEL_COUNTS}")
    metadata = json.loads((out / f"metadata-{labels}.json").read_text(encoding="utf-8"))
    inventory = metadata["labels"]
    if metadata["format"] != FORMAT or len(inventory) != labels:
        raise ValueError("Incompatible CRF metadata")
    names = {str(i): label for i, label in enumerate(inventory, 1)}
    tagger = pycrfsuite.Tagger()
    tagger.open(str(out / f"model-{labels}.crfsuite"))
    if any(tag != "O" and (tag[0] not in "BI" or tag[1:] not in names) for tag in tagger.labels()):
        raise ValueError("Model contains tags outside its inventory")
    lock = Lock()

    def predict(text: str) -> set[Span]:
        offsets, rows = _features(text)
        if not rows:
            return set()
        with lock:
            tags = tagger.tag(rows)
        return _decode(offsets, tags, names)

    return predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=int, choices=LABEL_COUNTS, required=True)
    parser.add_argument("--max-iterations", type=int, default=35)
    args = parser.parse_args()
    meta = train(args.data, args.out, args.labels, args.max_iterations)
    print(f"Exported model-{args.labels}.crfsuite ({meta['model_bytes']:,} bytes) to {args.out}", flush=True)


if __name__ == "__main__":
    main()
