"""Audit the ADR0009 Powpowpow23 release and export local evaluation data only."""

import argparse
import json
import os
import platform
import re
import sys
import unicodedata
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq
import pymorphy3

if __package__:
    from .corpus import LABELS
else:
    from corpus import LABELS


REVISION = "55acbec07fb04a18455111a34337cb515a7f821e"
HUB = "https://huggingface.co/datasets/Powpowpow23/ru-pii-ner-data"
EXPECTED = {
    "train": ("c11eb34f60a2fb6dbf43fe2ba38f9af6e9d7eee0e73f8c63cdf622e882c8d16e",
              104111, 19287, 449285, 2703),
    "validation": ("f0214bc318d4bd38808671f4a95a95acabea118cc846334dd29a8f753a9d8cd2",
                   11298, 5157, 46663, 855),
}
SOURCE_LABELS = {"FULL_NAME", "DATE_OF_BIRTH", "BIRTH_PLACE", "PASSPORT", "CITIZENSHIP", "PASSPORT_ISSUER", "DEPARTMENT_CODE", "PASSPORT_ISSUE_DATE", "DRIVER_LICENSE", "ADDRESS", "COUNTRY", "POSTCODE", "CITY", "STREET", "HOUSE", "APARTMENT", "EMAIL", "PHONE", "INN", "CARD_NUMBER", "CVV", "PIN", "CARDHOLDER_NAME", "REGION", "DISTRICT"}
MAP = {
    "DATE_OF_BIRTH": "ДАТА_РОЖДЕНИЯ", "BIRTH_PLACE": "МЕСТО_РОЖДЕНИЯ",
    "PASSPORT_ISSUER": "ПАСПОРТ_КЕМ_ВЫДАН", "COUNTRY": "СТРАНА",
    "CITY": "ГОРОД", "STREET": "УЛИЦА",
}
ADDRESS_COMPONENTS = {"COUNTRY", "CITY", "STREET"}
NAME_TYPES = {"FULL_NAME", "CARDHOLDER_NAME"}
NAME_WORD = re.compile(r"[^\W\d_]+")
TOKEN = re.compile(r"\w+|[^\w\s]")
KEYS = ("group", "normalized_text", "typed_masked_layout", "untyped_masked_layout")
MAX_CHARS = 300


class AuditError(Exception):
    """Error containing only fixed diagnostic messages, never source values."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def fold(text):
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")


def normalize(text):
    return "".join(fold(text).split())


def digest(text):
    return sha256(text.encode("utf-8")).digest()


def masks(text, spans):
    typed, union = [], []
    cursor = 0
    for start, end, label in sorted(spans, key=lambda span: (span[0], -span[1])):
        # Publisher's outer-first typed signature; additionally union all
        # overlapping/adjacent spans for a stricter, label-agnostic comparison.
        if start >= cursor:
            typed.extend((text[cursor:start], f"<{label}>"))
            cursor = end
        if union and start <= union[-1][1]:
            union[-1] = (union[-1][0], max(end, union[-1][1]))
        else:
            union.append((start, end))
    typed.append(text[cursor:])
    cursor = 0
    untyped = []
    for start, end in union:
        untyped.append(normalize(text[cursor:start]))
        cursor = end
    untyped.append(normalize(text[cursor:]))
    # Hash a list of gaps so the mask marker cannot collide with literal text.
    return digest(normalize("".join(typed))), digest(json.dumps(untyped, ensure_ascii=False))


def name_keyer():
    morph = pymorphy3.MorphAnalyzer()

    @lru_cache(maxsize=65536)
    def forms(word):
        parses = morph.parse(word)
        names = {fold(p.normal_form) for p in parses
                 if p.tag.grammemes & {"Name", "Surn", "Patr"}}
        return names | {word} | ({fold(parses[0].normal_form)} if not names and parses else set())

    def keys(text, spans):
        return {lemma for start, end, label in spans if label in NAME_TYPES
                for word in NAME_WORD.findall(fold(text[start:end]))
                for lemma in forms(word)}

    return keys


def overlaps(spans):
    for i, first in enumerate(spans):
        a, b, _ = first
        for second in spans[i + 1:]:
            c, d, _ = second
            if a < d and c < b:
                yield first, second


def project(text, spans, supervised):
    mapped = sorted((a, b, MAP[label]) for a, b, label in spans if label in MAP)
    if not mapped:
        return None, "no_mapped_positive"
    for first, second in overlaps(spans):
        a, b, left = first
        c, d, right = second
        if left not in MAP and right not in MAP:
            continue
        if ((left == "ADDRESS" and right in ADDRESS_COMPONENTS and a <= c < d <= b
             and (a, b) != (c, d)) or
                (right == "ADDRESS" and left in ADDRESS_COMPONENTS and c <= a < b <= d
                 and (a, b) != (c, d))):
            continue
        return None, "ambiguous_mapped_overlap"
    tokens = list(TOKEN.finditer(text))
    starts = {match.start() for match in tokens}
    ends = {match.end() for match in tokens}
    if any(a not in starts or b not in ends for a, b, _ in mapped):
        return None, "mapped_boundary_not_token_aligned"
    available = {MAP[label] for label in supervised if label in MAP}
    return {"text": text, "entities": [{"start": a, "end": b, "type": label}
                                       for a, b, label in mapped],
            "supervised": [label for label in LABELS if label in available]}, None


def audit(paths, seed, size):
    require(len(set(MAP.values())) == len(MAP) and set(MAP.values()) <= set(LABELS)
            and MAP.keys() <= SOURCE_LABELS, "Unexpected label map")
    inputs, split_stats, indexes = {}, {}, {}
    name_keys = name_keyer()
    ids, train_names, validation_names = set(), set(), set()
    candidate_hits, rejections = Counter(), Counter()
    candidates = []
    for split, (checksum, rows, groups, entities, empty) in EXPECTED.items():
        path = paths[split]
        with path.open("rb") as source:
            actual = file_digest(source, "sha256").hexdigest()
            require(actual == checksum, f"{split}: pinned Parquet SHA-256 mismatch")
            source.seek(0)
            inputs[split] = {"url": f"{HUB}/resolve/{REVISION}/data/{split}.parquet",
                             "sha256": actual, "bytes": os.fstat(source.fileno()).st_size}
            idx = indexes[split] = {key: set() for key in KEYS}
            counts, labels, supervision = Counter(), Counter(), Counter()
            overlap_pairs = Counter(nested=0, coextensive=0, crossing=0)
            fields = ["id", "group_id", "text", "entities", "supervised_types", "origin",
                      "dataset_version", "a1_training_ancestor", "development_exposed"]
            parquet = pq.ParquetFile(source)
            require(set(fields) <= set(parquet.schema_arrow.names), "Required Parquet columns missing")
            for batch in parquet.iter_batches(columns=fields, batch_size=2048):
                for row in batch.to_pylist():
                    text, row_id, group = row["text"], row["id"], row["group_id"]
                    require(all(isinstance(x, str) and x.strip() for x in (text, row_id, group))
                            and row_id not in ids, "Empty text/ID/group or duplicate ID")
                    ids.add(row_id)
                    require(row["origin"] == "synthetic" and row["dataset_version"] == "0.1.0"
                            and row["a1_training_ancestor"] is (split == "train")
                            and (split == "train" or row["development_exposed"] is True),
                            "Unexpected source provenance")
                    supervised = set(row["supervised_types"])
                    require(supervised <= SOURCE_LABELS and len(supervised) == len(row["supervised_types"]),
                            "Invalid source supervision")
                    spans = [(e["start"], e["end"], e["type"]) for e in row["entities"]]
                    require(len(set(spans)) == len(spans), "Duplicate source span")
                    for a, b, label in spans:
                        require(type(a) is int and type(b) is int and 0 <= a < b <= len(text)
                                and text[a:b].strip() and label in supervised,
                                "Invalid source span bounds, content, or supervision")
                    labels.update(label for _, _, label in spans)
                    supervision.update(supervised)
                    counts.update(rows=1, entities=len(spans), empty_entities=int(not spans),
                                  short_rows=int(len(text) <= MAX_CHARS))
                    pairs = list(overlaps(spans))
                    counts["rows_with_overlaps"] += bool(pairs)
                    for (a, b, _), (c, d, _) in pairs:
                        kind = ("coextensive" if (a, b) == (c, d) else
                                "nested" if (a <= c and d <= b) or (c <= a and b <= d) else "crossing")
                        overlap_pairs[kind] += 1
                    keys = dict(zip(KEYS, (group, digest(normalize(text)), *masks(text, spans)), strict=True))
                    for key, value in keys.items():
                        idx[key].add(value)
                    names = name_keys(text, spans)
                    has_name = any(label in NAME_TYPES for _, _, label in spans)
                    counts["rows_with_annotated_name"] += has_name
                    counts["annotated_name_rows_without_keys"] += has_name and not names
                    if split == "train":
                        train_names.update(names)
                        continue
                    validation_names.update(names)
                    name_hit = bool(names & train_names)
                    counts["rows_with_train_name_key"] += name_hit
                    if len(text) > MAX_CHARS:
                        rejections["too_long"] += 1
                        continue
                    projected, reason = project(text, spans, supervised)
                    if reason:
                        rejections[reason] += 1
                        continue
                    hits = [key for key, value in keys.items() if value in indexes["train"][key]]
                    if name_hit:
                        hits.append("name_key")
                    if has_name and not names:
                        hits.append("unkeyed_annotated_name")
                    candidate_hits.update(hits)
                    if hits:
                        rejections[hits[0]] += 1
                        continue
                    candidates.append((digest(f"{seed}:{row_id}"), keys, names, projected))
            require((counts["rows"], len(idx["group"]), counts["entities"], counts["empty_entities"])
                    == (rows, groups, entities, empty), f"{split}: publisher count mismatch")
            split_stats[split] = {**counts, "unique_keys": {k: len(v) for k, v in idx.items()},
                                  "source_label_spans": labels, "source_supervised_rows": supervision,
                                  "overlap_pairs": overlap_pairs}

    taken = {key: set() for key in KEYS}
    selected, selected_names = [], set()
    selected_named_rows = 0
    for _, keys, names, row in sorted(candidates, key=lambda item: item[0]):
        if any(value in taken[key] for key, value in keys.items()):
            continue
        selected.append(row)
        selected_names.update(names)
        selected_named_rows += bool(names)
        for key, value in keys.items():
            taken[key].add(value)
        if len(selected) == size:
            break
    require(len(selected) == size, "Too few eligible disjoint validation rows for requested size")
    selected_overlap = {key: len(taken[key] & indexes["train"][key]) for key in KEYS}
    selected_overlap["name_key"] = len(selected_names & train_names)
    require(not any(selected_overlap.values()), "Unexpected export/train overlap")
    require(all(len(values) == size for values in taken.values()), "Unexpected within-export duplicate")
    support = Counter(e["type"] for row in selected for e in row["entities"])
    report = {
        "audit_schema_version": 1,
        "source": {"repository": HUB, "revision": REVISION, "license": "Apache-2.0",
                   "license_url": f"{HUB}/blob/{REVISION}/LICENSE", "files": inputs},
        "environment": {"python": platform.python_version(), "unicode": unicodedata.unidata_version,
                        **{pkg: version(pkg) for pkg in ("pyarrow", "pymorphy3", "pymorphy3-dicts-ru",
                                                           "dawg2-python")}},
        "splits": split_stats,
        "source_validation_vs_train_unique_key_overlap": {
            **{key: len(indexes["train"][key] & indexes["validation"][key]) for key in KEYS},
            "name_key": len(train_names & validation_names),
        },
        "name_key_counts": {"train": len(train_names), "validation": len(validation_names),
                            "export": len(selected_names)},
        "projection": {"map": MAP, "unmapped_source_labels": sorted(SOURCE_LABELS - MAP.keys()),
                       "unmapped_project_labels": [label for label in LABELS if label not in MAP.values()]},
        "selection": {"seed": seed, "max_codepoints": MAX_CHARS,
                      "requested_rows": size, "eligible_before_within_export_dedup": len(candidates),
                      "first_rejection_reason": rejections, "all_candidate_train_filter_hits": candidate_hits},
        "export": {"role": "local evaluation only", "source_split": "validation", "rows": size,
                   "min_codepoints": min(len(row["text"]) for row in selected),
                   "max_codepoints": max(len(row["text"]) for row in selected),
                   "rows_with_annotated_name": selected_named_rows,
                   "mapped_spans": sum(support.values()),
                   "label_spans": {label: support[label] for label in MAP.values()},
                   "supervised_rows": Counter(label for row in selected for label in row["supervised"]),
                   "unique_keys": {key: len(values) for key, values in taken.items()},
                   "vs_source_train_unique_key_overlap": selected_overlap},
    }
    return report, selected


def write_atomic(path, data):
    # NamedTemporaryFile starts at 0600; preserve that mode on replacement.
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--size", type=int, choices=range(300, 501), default=400, metavar="300..500")
    args = parser.parse_args()
    try:
        report, selected = audit({"train": args.train, "validation": args.validation}, args.seed, args.size)
        payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                          for row in selected).encode("utf-8")
        report["export"]["sha256"] = sha256(payload).hexdigest()
        args.out.mkdir(parents=True, exist_ok=True)
        write_atomic(args.out / "external.jsonl", payload)
        write_atomic(args.out / "audit.json", (json.dumps(report, ensure_ascii=False, indent=2,
                                                         sort_keys=True) + "\n").encode("utf-8"))
    except AuditError as exc:
        sys.exit(f"Audit failed: {exc}")
    except Exception as exc:  # noqa: BLE001 - prevent disclosure of source values
        # Parser/library exceptions can include source contents.
        sys.exit(f"Audit failed: {type(exc).__name__}; details omitted to protect source values")
    print(f"Audited train and validation; exported {args.size} local evaluation rows.")


if __name__ == "__main__":
    main()
