"""Convert pinned NEREL v1.1 BRAT annotations to character-offset JSONL."""
import argparse
import collections
import hashlib
import json
import re
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "8f07d3e410f322d5dbf6b68b13fbf4a4aa077fe9"
URL = f"https://codeload.github.com/nerel-ds/NEREL/zip/{COMMIT}"
SHA = "695fd6fdc443fa9ed7a910138a7fa9fcbd886cff011e6b2d64f67c56b3c873ea"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.exists():
        urllib.request.urlretrieve(URL, args.archive)
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("archive checksum mismatch")
    stats = collections.Counter()
    classes = collections.Counter()
    seen = set()
    with zipfile.ZipFile(args.archive) as archive, args.output.open("x", encoding="utf-8", newline="\n") as out:
        names = set(archive.namelist())
        root = f"NEREL-{COMMIT}/NEREL-v1.1"
        for split in ("test", "dev", "train"):
            prefix = f"{root}/{split}/"
            for name in sorted(n for n in names if n.startswith(prefix) and n.endswith(".txt")):
                stats[f"{split}_source"] += 1
                raw = archive.read(name).decode("utf-8")
                if not raw.strip() or len(raw) > 25000:
                    stats["length_excluded"] += 1
                    continue
                digest = hashlib.sha256(raw.encode()).hexdigest()
                if digest in seen:
                    stats["duplicate_text"] += 1
                    continue
                entities = []
                ann = archive.read(name[:-4] + ".ann").decode("utf-8")
                for line in ann.splitlines():
                    if not line.startswith("T"):
                        continue
                    fields = line.split("\t", 2)
                    if len(fields) != 3:
                        stats["invalid_annotation"] += 1
                        continue
                    match = re.fullmatch(r"(\S+) (\d+) (\d+)", fields[1])
                    if not match:
                        stats["discontinuous_or_invalid"] += 1
                        continue
                    typ, a, b = match.groups()
                    a, b = int(a), int(b)
                    if not 0 <= a < b <= len(raw) or raw[a:b] != fields[2]:
                        stats["offset_mismatch"] += 1
                        continue
                    entities.append({"start": a, "end": b, "type": typ})
                entities.sort(key=lambda e: (e["start"], -e["end"], e["type"]))
                unique = []
                keys = set()
                for e in entities:
                    key = (e["start"], e["end"], e["type"])
                    if key in keys:
                        stats["duplicate_entity"] += 1
                        continue
                    keys.add(key)
                    unique.append(e)
                if not unique:
                    stats["empty_excluded"] += 1
                    continue
                seen.add(digest)
                for i, e in enumerate(unique):
                    classes[e["type"]] += 1
                    if any(p["start"] <= e["start"] and e["end"] <= p["end"]
                           and (p["start"], p["end"]) != (e["start"], e["end"])
                           for p in unique[:i]):
                        stats["nested_entities"] += 1
                stats[f"{split}_written"] += 1
                out.write(json.dumps({"id": "nerel:" + split + ":" + Path(name).stem,
                                      "split": split, "text": raw, "entities": unique},
                                     ensure_ascii=False) + "\n")
    print(json.dumps({"counts": stats, "types": classes,
                      "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()},
                     ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
