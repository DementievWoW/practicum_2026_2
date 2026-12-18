"""Convert NVIDIA Nemotron-PII's pinned English test split into CPU90 gold."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata
import urllib.request

import pyarrow.parquet as pq

REVISION = "b70ffaf5ff39e079776134c5bf4381f00a9fd1ed"
SOURCE_SHA256 = "1a4b0512ecb5370f0992d29d0f9c07351e6de13f0d7ea33bb18cecb984780247"
SOURCE = f"https://huggingface.co/datasets/nvidia/Nemotron-PII/resolve/{REVISION}/data/test-00000-of-00001.parquet"
# Direct correspondences only. Generic dates, IDs, PINs and account numbers
# have no unambiguous counterpart in the Russian-specific inventory.
DIRECT = {
    "first_name": "ИМЯ", "last_name": "ФАМИЛИЯ", "date_of_birth": "ДАТА_РОЖДЕНИЯ",
    "company_name": "ОРГАНИЗАЦИЯ", "email": "EMAIL", "url": "URL",
    "occupation": "ДОЛЖНОСТЬ", "phone_number": "ТЕЛЕФОН", "country": "СТРАНА",
    "city": "ГОРОД", "state": "МЕСТОПОЛОЖЕНИЕ",
    "postcode": "ИНДЕКС", "user_name": "ЛОГИН", "password": "ПАРОЛЬ",
    "ipv4": "IP", "ipv6": "IP", "mac_address": "MAC", "swift_bic": "SWIFT",
    "http_cookie": "COOKIE", "api_key": "ТОКЕН", "coordinate": "ГЕОЛОКАЦИЯ",
    "cvv": "КАРТА_CVV",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def convert(source, output):
    if digest(source) != SOURCE_SHA256:
        raise ValueError("Source SHA-256 differs from pinned Hugging Face file")
    output.mkdir(parents=True, exist_ok=True)
    stats, labels, kept_labels, excluded_labels = Counter(), Counter(), Counter(), Counter()
    seen = set()
    with (output / "eval.jsonl").open("x", encoding="utf-8") as out:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=256, columns=["text", "spans"]):
            for row in batch.to_pylist():
                stats["documents"] += 1
                t = row["text"]
                try:
                    spans = ast.literal_eval(row["spans"])
                except (ValueError, SyntaxError, TypeError):
                    stats["invalid_span_encoding"] += 1
                    continue
                if not isinstance(spans, list):
                    stats["invalid_span_encoding"] += 1
                    continue
                valid = True
                intervals = []
                for s in spans:
                    if not isinstance(s, dict):
                        valid = False
                        continue
                    a, b, label = s.get("start"), s.get("end"), s.get("label")
                    if isinstance(label, str):
                        labels[label] += 1
                    if (type(a) is not int or type(b) is not int or not isinstance(label, str)
                            or not isinstance(t, str) or not 0 <= a < b <= len(t)
                            or t[a:b] != s.get("text")):
                        valid = False
                        stats["invalid_or_mismatched_spans"] += 1
                    else:
                        intervals.append((a, b, label))
                if not valid:
                    stats["invalid_document_offsets"] += 1
                    continue
                intervals.sort()
                if any(a < prev_b for (_, prev_b, _), (a, _, _) in zip(intervals, intervals[1:])):
                    stats["overlapping_document_spans"] += 1
                    continue
                if not t.strip() or len(t) > 25000:
                    stats["outside_text_contract"] += 1
                    continue
                key = hashlib.sha256(normalize(t).encode()).digest()
                if key in seen:
                    stats["normalized_duplicate_documents"] += 1
                    continue
                seen.add(key)
                entities = []
                for a, b, label in intervals:
                    if label in DIRECT:
                        entities.append({"start": a, "end": b, "type": DIRECT[label]})
                        kept_labels[label] += 1
                    else:
                        excluded_labels[label] += 1
                stats["kept_documents"] += 1
                stats["mapped_spans"] += len(entities)
                stats["documents_without_mapped_gold"] += not entities
                out.write(json.dumps({"text": t, "entities": entities}, ensure_ascii=False) + "\n")
    metadata = {
        "source": SOURCE, "revision": REVISION, "split": "test", "language": "en",
        "license": "CC BY 4.0", "attribution": "NVIDIA, Nemotron-PII (2025)",
        "source_sha256": digest(source), "eval_sha256": digest(output / "eval.jsonl"),
        "mapping": DIRECT, "statistics": dict(stats), "source_labels": dict(labels),
        "kept_source_labels": dict(kept_labels), "unmapped_labels_in_kept_documents": dict(excluded_labels),
        "policy": "Exact source text slices for all spans; reject overlapping or invalid documents. "
                  "Deduplicate by NFKC, casefold and whitespace. Keep documents without mapped labels. "
                  "Unmapped labels are excluded from evaluation; English synthetic data may differ from Russian target.",
    }
    with (output / "metadata.json").open("x", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(stats), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="Local copy of pinned test parquet")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.source or args.output / "test-00000-of-00001.parquet"
    if not args.source and not source.exists():
        urllib.request.urlretrieve(SOURCE, source)
    convert(source, args.output)


if __name__ == "__main__":
    main()
