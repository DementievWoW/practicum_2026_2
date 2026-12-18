"""Convert the pinned Alexen official test split to external evaluation JSONL."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata
import urllib.request

import pyarrow.parquet as pq

REV = "6d789135b9adac58d53ceba712801918630992bf"
BASE = f"https://huggingface.co/datasets/alexen2/pii-ner-ru-benchmark/resolve/{REV}"
MAPPING = {"PHONE": "ТЕЛЕФОН", "EMAIL": "EMAIL"}


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    source = work / "test.parquet"
    url = BASE + "/data/test-00000-of-00001.parquet"
    if not source.exists():
        urllib.request.urlretrieve(url, source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != '70f041b0304626d36b4fd6b18f870934aa16a4a4456122bdf3023163cef25220':
        raise ValueError("Test parquet checksum mismatch")
    counts, tags, seen = Counter(), Counter(), set()
    with (work / "eval.jsonl").open("x", encoding="utf-8") as out:
        for row in pq.read_table(source).to_pylist():
            counts["input"] += 1
            tokens, labels = row["tokens"], row["ner_tags"]
            if len(tokens) != len(labels) or any(not t or t.strip() != t for t in tokens):
                counts["invalid_tokens"] += 1
                continue
            tags.update(labels)
            # Original whitespace is unavailable. Join every token identically,
            # independent of labels. Offsets refer to this reconstructed text.
            text = " ".join(tokens)
            key = normalize(text)
            if not key or len(text) > 25000:
                counts["invalid_text"] += 1
                continue
            if key in seen:
                counts["duplicate"] += 1
                continue
            entities = []
            offset = 0
            active = None
            valid = True
            for token, tag in zip(tokens, labels, strict=True):
                end = offset + len(token)
                if tag == "O":
                    active = None
                else:
                    parts = tag.split("-", 1)
                    if len(parts) != 2 or parts[0] not in ("B", "I"):
                        valid = False
                        break
                    prefix, kind = parts
                    if prefix == "I":
                        if active != kind:
                            valid = False
                            break
                        if kind in MAPPING:
                            entities[-1]["end"] = end
                    elif kind in MAPPING:
                        entities.append({"type": MAPPING[kind], "start": offset, "end": end})
                    active = kind
                offset = end + 1
            if not valid:
                counts["invalid_bio"] += 1
                continue
            seen.add(key)
            counts["output"] += 1
            counts["without_mapped_gold"] += not entities
            for entity in entities:
                counts["entity_" + entity["type"]] += 1
            out.write(json.dumps({"text": text, "entities": entities}, ensure_ascii=False) + "\n")
    metadata = {"source": url, "revision": REV,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "output_sha256": hashlib.sha256((work / "eval.jsonl").read_bytes()).hexdigest(),
                "split": "test", "mapping": MAPPING, "counts": dict(counts), "tags": dict(tags),
                "reconstruction": "Single space between all tokens, independent of labels; original whitespace unavailable.",
                "deduplication": "NFKC, casefold, whitespace collapse; within split only.",
                "excluded": "PER has no name-component labels in target schema."}
    (work / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(counts), ensure_ascii=False))


if __name__ == "__main__":
    main()
