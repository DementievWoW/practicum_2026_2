"""Grouped resampling for two real CLI outputs on the local C200 and E7 mix."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

import cpu90_audit as audit
import cpu90_images as scores
import cpu90_ocr as ocr
import cpu90_resample as samples
import cpu90_text as texts
import scraber80
import v3_ocr as boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    gold = json.loads((args.work/"gold.json").read_text())
    hashes = {}
    groups = {}
    for mode, name, key, similarity in (
            ("text", "text_pred.jsonl", "spans", scores.text_iou),
            ("image", "img_pred.jsonl", "boxes", boxes._iou)):
        sources = (texts.rows_for("c200-blind") if mode == "text" else
                   [json.loads(s) for s in ocr.PAGES.read_text().splitlines()])
        arms = []
        for output in (args.baseline, args.candidate):
            path = output/name
            hashes.setdefault(name, []).append(scraber80.file_hash(path))
            rows = {r["id"]: r["entities"] for r in map(json.loads, path.read_text().splitlines())}
            if set(rows) != set(gold[mode]):
                raise ValueError("Missing or unexpected records")
            arms.append(rows)
        groups[mode] = []
        for j, src in enumerate(sources):
            uid = f"seen-{j:04d}"
            truth = gold[mode][uid][key]
            family = (src["family_id"] if mode == "text" else re.sub(r"(?:-[01])?-\d+$", "", src["id"]))
            data = []
            for rows in arms:
                predictions = [(e["type"], e["bbox"] if mode == "image" else [e["start"],e["end"]])
                               for e in rows[uid]]
                data.append(samples.counts(truth, predictions, similarity))
            groups[mode].append((src["id"], family, np.array(data)))
    result = {"sha256": hashes, "iterations": samples.ITERATIONS, "seed": samples.SEED}
    for split, index in (("document", 0), ("family", 1)):
        stats = samples.compare(groups["text"], groups["image"], index)
        stats["arms"] = dict(zip(("baseline", "candidate"), stats["arms"].values(), strict=True))
        result[split] = stats
        print(split, stats["arms"]["candidate"], stats["valid"])
    audit.save(args.out, result)


if __name__ == "__main__":
    main()
