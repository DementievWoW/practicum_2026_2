"""Audit exact normalized document and annotated-value overlap without emitting text."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/ner"
CONTROLS = [
    "ml_scraber/c200/cal.jsonl", "ml_scraber/c200/dev.jsonl",
    "ml_scraber/c200/blind.jsonl", "lex-data/train.jsonl",
    "cycle/data/dev.jsonl", "cycle/data/holdout.jsonl",
    "hard-c4/experiment/held.jsonl",
    "ml_scraber/roadmap/controls/calibration.jsonl",
    "ml_scraber/roadmap/controls/dev.jsonl", "ml_scraber/roadmap/controls/final.jsonl",
    "ml_scraber/cpu90-16/sol-unseen-blind.jsonl",
    "ml_scraber/cpu90-15/sol-cross-blind.jsonl",
    "ml_scraber/cpu90-15/sol-cross-extra-blind.jsonl",
    "ml_scraber/cpu90-12/balanced.jsonl", "ml_scraber/cpu90-12/contrast.jsonl",
    "ml_scraber/cpu90-12/diverse.jsonl", "ml_scraber/cpu90-15/cross.jsonl",
    "ml_scraber/cpu90-16/unseen.jsonl",
]

def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())

def open_data(path, mode, **kwargs):
    # The Git distribution stores the 210,200-row synthetic training file compressed.
    if not path.exists() and path.name == "train.jsonl" and path.with_suffix(".jsonl.gz").is_file():
        return gzip.open(path.with_suffix(".jsonl.gz"), mode, **kwargs)
    return path.open(mode, **kwargs)


def digest(path):
    h = hashlib.sha256()
    with open_data(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def rows(path):
    with open_data(path, "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)

def values(row):
    text = row["text"]
    for e in row.get("entities", []):
        a, b = e["start"], e["end"]
        if not 0 <= a < b <= len(text):
            raise ValueError("Invalid annotation offsets")
        label = e.get("type", e.get("label"))
        if not label:
            raise ValueError("Missing annotation label")
        yield label, norm(text[a:b])

def index(path, with_values=False):
    docs, typed, untyped = set(), set(), set()
    n = 0
    for row in rows(path):
        n += 1
        docs.add(norm(row["text"]))
        if with_values:
            for label, value in values(row):
                if value:
                    typed.add((label, value))
                    untyped.add(value)
    return docs, typed, untyped, {"rows": n, "unique_documents": len(docs), "sha256": digest(path)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path)
    p.add_argument("--additional", action="store_true", help="Include alexen, scrub and Nemotron")
    p.add_argument("--output", type=Path, default=BASE / "ml_scraber/cpu90-17/external-overlap.json")
    args = p.parse_args()
    train = BASE / "ml_scraber/c200/train.jsonl"
    docs, typed, untyped, train_meta = index(train, True)
    controls = {}
    control_docs = set()
    for name in CONTROLS + ["public-example:text_input"]:
        path = (ROOT / "extracted/example_dataset/public/input/text_input.jsonl"
                if name == "public-example:text_input" else BASE / name)
        d, _, _, meta = index(path)
        controls[name] = (d, meta)
        control_docs.update(d)
    report = {
        "normalization": "Unicode NFKC, casefold, whitespace split/join",
        "train": dict(train_meta, unique_typed_values=len(typed), unique_values=len(untyped)),
        "reference_controls": {k: m for k, (_, m) in controls.items()},
        "datasets": {},
        "limits": [
            "Exact normalized equality only; no fuzzy, substring, template or semantic matching.",
            "Values use original character offsets and the exported label mapping; typed matches require identical labels.",
            "Untyped matches include values in any class. Counts of occurrences and unique typed values are separate.",
            "Reference controls are the enumerated local seen sets; coverage is not exhaustive of all historical experiments.",
            "No model was run. External corpora may be synthetic or partially annotated.",
        ],
    }
    sources = [("pow", "eval.jsonl"), ("san", "eval.jsonl"),
               ("multi", "eval.jsonl"), ("ru", "all.jsonl")]
    if args.additional:
        sources.extend([("alexen", "eval.jsonl"), ("scrub", "eval.jsonl"),
                        ("nemotron", "verified/eval.jsonl")])
    external = set()
    languages = Counter()
    for name, file in sources:
        path = args.scratch / ("luna-" + name) / file
        counts = Counter(annotations=0, typed_in_train=0, any_class_in_train=0)
        by_class = defaultdict(Counter)
        unique, matched = set(), set()
        for row in rows(path):
            counts["rows"] += 1
            doc = norm(row["text"])
            counts["repeated_in_external"] += doc in external
            if doc not in external:
                languages[row.get("lang", "en" if name == "nemotron" else "ru")] += 1
            external.add(doc)
            counts["documents_in_train"] += doc in docs
            counts["documents_in_any_control"] += doc in control_docs
            for key, (d, _) in controls.items():
                counts["control:" + key] += doc in d
            for label, value in values(row):
                if not value:
                    continue
                pair = (label, value)
                unique.add(pair)
                c = by_class[label]
                c["annotations"] += 1
                counts["annotations"] += 1
                if pair in typed:
                    matched.add(pair)
                    c["typed_in_train"] += 1
                    counts["typed_in_train"] += 1
                if value in untyped:
                    c["any_class_in_train"] += 1
                    counts["any_class_in_train"] += 1
        report["datasets"][name] = {
            "sha256": digest(path), "counts": dict(counts),
            "unique_typed_values": len(unique), "unique_typed_in_train": len(matched),
            "classes": {k: dict(v) for k, v in sorted(by_class.items())},
        }
    report["unique_external_texts"] = len(external)
    report["languages"] = languages
    with args.output.open("x", encoding="utf8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

if __name__ == "__main__":
    main()
