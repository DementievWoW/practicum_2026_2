"""Diagnostic only: vary punctuation spacing in token-only corpora without consulting labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import cpu90_audit as audit
import cpu90_external_run as runner
import cpu90_external_score as score


def compact(text):
    """Return a text-only alternate reconstruction and the map of character boundaries."""
    remove = set()
    for pattern in (r"(?<=[a-zA-Z0-9_]) [.@/-] (?=[a-zA-Z0-9_])", r"(?i:https?) : / / ",
                    r"\+ (?=\d)", r"(?<=[a-zA-Z0-9_/]) [=?&] (?=[a-zA-Z0-9_])"):
        for m in re.finditer(pattern, text):
            remove.update(i for i in range(*m.span()) if text[i] == " ")
    result, offsets = [], [0]
    for i, char in enumerate(text):
        if i not in remove:
            result.append(char)
        offsets.append(len(result))
    return "".join(result), offsets


def transform(row):
    t, offsets = compact(row["text"])
    entities = []
    for e in row["entities"]:
        a, b = e["start"], e["end"]
        left, right = offsets[a], offsets[b]
        if not (left < right and t[left:right].replace(" ", "") == row["text"][a:b].replace(" ", "")):
            raise ValueError("Reconstruction changed an entity's non-space characters")
        entities.append(dict(e, start=left, end=right))
    return dict(row, text=t, entities=entities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=False)
    alt = args.work/"variant.jsonl"
    counts, changed = Counter(), Counter()
    seen = set()
    with alt.open("x", encoding="utf-8") as out:
        for row in score.records(args.source):
            other = transform(row)
            counts["documents"] += 1
            counts["changed_documents"] += other["text"] != row["text"]
            seen.add(score.normalize(other["text"]))
            for a, b in zip(row["entities"], other["entities"], strict=True):
                if row["text"][a["start"]:a["end"]] != other["text"][b["start"]:b["end"]]:
                    changed[a["type"]] += 1
            print(json.dumps(other, ensure_ascii=False), file=out)
    counts["unique_after_reconstruction"] = len(seen)
    work = args.work/"replay"
    runner.run([alt], work, ["practicum-cpu:cpu90-09", "practicum-cpu:cpu90-10"])
    answers = [score.records(work/k/"text_pred.jsonl") for k in score.ARMS]
    pairs = []
    for i, (row, inp, *pred) in enumerate(zip(score.records(alt), score.records(work/"input/text_input.jsonl"),
                                              *answers, strict=True), 1):
        if inp != {"text": row["text"], "id": str(i)} or any(p["id"] != str(i) for p in pred):
            raise ValueError("Row order changed")
        pairs.append((row, [p["entities"] for p in pred]))
    result = {"source_sha256": runner.sha(args.source), "transform_sha256": runner.sha(Path(__file__)),
              "run": json.loads((work/"manifest.json").read_text()), "counts": counts,
              "changed_entities": changed, "direct": score.evaluate("sanorian", pairs, False)}
    audit.save(args.report, result)


if __name__ == "__main__":
    main()
