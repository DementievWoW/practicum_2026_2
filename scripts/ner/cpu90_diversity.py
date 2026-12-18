"""Measure value repetition and template overlap separately from document duplication."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import cpu90_audit as audit
import cpu90_generalization
import cpu90_hold
import cpu90_reserve
import cpu90_shift
import cpu90_transfer
import cpu90_ocr
import scraber80


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def fingerprint(row):
    text = row["text"]
    at, masked, values = 0, [], []
    for entity in sorted(row["entities"], key=lambda e: e["start"]):
        a, b, label = (entity[k] for k in ("start", "end", "type"))
        if label not in audit.LABELS:
            continue
        if not (type(a) is type(b) is int and at <= a < b <= len(text)):
            raise ValueError(f"Bad spans in {row['id']}")
        value = normalize(text[a:b])
        if not value:
            raise ValueError(f"Empty value in {row['id']}")
        values.append((label, value))
        masked.extend([text[at:a], "<" + label + ">"])
        at = b
    masked.append(text[at:])
    template = re.sub(r"\d+", "#", normalize("".join(masked)))
    return scraber80.text_hash(text), template, tuple(values)


class Reference:
    def __init__(self):
        self.documents, self.templates, self.values = set(), set(), set()

    def add(self, rows):
        for doc, template, values in rows:
            self.documents.add(doc)
            self.templates.add(template)
            self.values.update(values)


def summarize(rows, references):
    batch = [fingerprint(row) for row in rows]
    documents = Counter(f[0] for f in batch)
    positive = [(doc, key, vals) for doc, key, vals in batch if vals]
    templates = Counter(key for _, key, _ in positive)
    mentions = Counter(v for _, _, vals in positive for v in vals)
    unique = Counter(label for label, _ in mentions)
    grouped = defaultdict(set)
    for row, (_, _, values) in zip(rows, batch):
        for k, _ in values:
            grouped[k].add(row.get("family", row.get("family_id", row.get("style"))))
    summary = dict(rows=len(batch), positive=len(positive), unique_texts=len(documents),
                   positive_typed_templates=len(templates),
                   most_common_template_count=max(templates.values(), default=0),
                   unique_ordered_positive_value_groups=len({values for _, _, values in positive}),
                   mentions=mentions.total(), unique_label_values=len(mentions),
                   unique_values_by_class=unique,
                   families_by_class={k: len(v-{None}) for k, v in grouped.items()},
                   overlaps={})
    for name, reference in references.items():
        summary["overlaps"][name] = {
            "rows_with_same_text": sum(count for doc, count in documents.items()
                                       if doc in reference.documents),
            "positive_rows_with_same_template": sum(n for t, n in templates.items()
                                                    if t in reference.templates),
            "mentions_with_known_typed_value": sum(n for k, n in mentions.items()
                                                    if k in reference.values),
            "unique_typed_values_in_common": sum(k in reference.values for k in mentions),
            "positive_rows_with_all_values_new": sum(
                all(v not in reference.values for v in vals) for _, _, vals in positive),
        }
    return summary, batch


def read(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def sources(extra):
    yield "c200-blind", list(read(audit.c200.DIRECTORY/"blind.jsonl"))
    yield "E7", [{"text": r["gold_text"], "id": r["id"], "entities": [
        {"start": a, "end": b, "type": k} for a,b,k in r["gold"]]}
        for r in read(cpu90_ocr.PAGES)]
    for name, generator in (("shift", cpu90_shift), ("hold", cpu90_hold),
                            ("reserve", cpu90_reserve), ("transfer", cpu90_transfer),
                            ("generalization", cpu90_generalization)):
        yield name, list(generator.generate())
    if extra:
        yield "diverse", list(read(extra))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--extra", type=Path)
    args = parser.parse_args()
    train_path = audit.c200.DIRECTORY/"train.jsonl"
    train, earlier = Reference(), Reference()
    train.add(fingerprint(row) for row in read(train_path))
    report = {"source_sha256": scraber80.file_hash(Path(__file__)),
              "training_file_sha256": scraber80.file_hash(train_path),
              "train_unique_texts": len(train.documents), "datasets": {}}
    if args.extra:
        report["extra_sha256"] = scraber80.file_hash(args.extra)
    for name, rows in sources(args.extra):
        stats, batch = summarize(rows, {"train": train, "earlier_in_order": earlier})
        stats["ordered_data_sha256"] = hashlib.sha256(
            json.dumps(batch, separators=(",", ":")).encode()).hexdigest()
        report["datasets"][name] = stats
        earlier.add(batch)
        print(name, {k: v for k,v in stats.items() if not isinstance(v, dict)}, stats["overlaps"])
    report["order"] = list(report["datasets"])
    audit.save(args.out, report)


if __name__ == "__main__":
    main()
