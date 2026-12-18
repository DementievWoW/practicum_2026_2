"""Worker: ROLE and NN supplied. Read ONLY experiments/ner/dual-v2/{labels.json,schema.json},
extracted/docs/classes.md and experiments/ner/dual-v2/recheck/input/NN.jsonl.
Read all rows. Independently annotate each synthetic text from scratch, no other
answers, code-based labels or outside services. Apply_patch ONLY
experiments/ner/dual-v2/recheck/ROLE/NN.jsonl. Each line JSON:
[id,[[numericClass,"literal substring"],...],"high" or "medium" or "low","краткое основание решения на русском"]
Use [] for no entities. Add 1-based occurrence as span third item for repeated literals.
Exact Unicode, no overlaps or template IDs. Preserve OCR. If ambiguous mark low or
medium, never infer attributes. No values in reasons. Validate and correct via
python -B scripts/ner/recheck.py ROLE NN. Return count only, no helpers.
"""

import json
import sys
from collections import Counter

import dual_label as dl

BASE = dl.BASE / "dual-v2"
OUT = BASE / "recheck"
SOURCE = BASE / "third50/remaining.jsonl"
SCHEMA = dl.extended_schema()


def prepare():
    rows = list(map(json.loads, SOURCE.read_text().splitlines()))
    for role in ("input", "luna", "sol"):
        (OUT / role).mkdir(parents=True, exist_ok=True)
    parts = []
    for i in range(50):
        group = rows[i::50]
        text = "".join(dl.encode([n, r["text"]]) + "\n" for n, r in enumerate(group, 1))
        dl.publish(OUT / "input" / f"{i:02}.jsonl", text, True)
        parts.append(
            {
                "batch": f"{i:02}",
                "ids": [r["id"] for r in group],
                "sha256": dl.digest(text),
            }
        )
    dl.publish(OUT / "manifest.json", dl.encode(parts), True)
    print(len(rows), len(parts))


def validate(role, part, texts):
    out = {}
    path = OUT / role / (part["batch"] + ".jsonl")
    for line in path.read_text().splitlines():
        i, spans, level, why = json.loads(line)
        if (
            type(i) != int
            or i in out
            or level not in ("high", "medium", "low")
            or not isinstance(why, str)
            or not why.strip()
        ):
            raise ValueError(i)
        try:
            entities = dl.decode(texts[i], spans, list(SCHEMA))
        except ValueError as exc:
            raise ValueError(f'{role} {part["batch"]} row {i}: {exc}') from exc
        out[i] = {
            "entities": entities,
            "confidence": level,
            "reason": why,
        }
    if out.keys() != texts.keys():
        raise ValueError(texts.keys() - out.keys())
    return out


def main(args):
    if args == ["--prepare"]:
        prepare()
        return
    dl.OUT = OUT
    parts = json.loads((OUT / "manifest.json").read_text())
    if args:
        role, num = args
        part = next(p for p in parts if p["batch"] == num)
        print(len(validate(role, part, dl.packet(part))))
        return
    source = {r["id"]: r for r in map(json.loads, SOURCE.read_text().splitlines())}
    counts = Counter()
    report = []
    for p in parts:
        texts = dl.packet(p)
        luna, sol = (validate(role, p, texts) for role in ("luna", "sol"))
        for i, k in enumerate(p["ids"], 1):
            prior = source.pop(k)
            if prior["text"] != texts[i]:
                raise ValueError(k)
            same = luna[i]["entities"] == sol[i]["entities"]
            confident = luna[i]["confidence"] == sol[i]["confidence"] == "high"
            tag = "different" if not same else "both_high" if confident else "uncertain"
            counts[tag] += 1
            report.append(
                {
                    "id": k,
                    "text": texts[i],
                    "status": tag,
                    "luna": luna[i],
                    "sol": sol[i],
                }
            )
    if source:
        raise ValueError("Unreviewed documents")
    dl.publish(OUT / "review.jsonl", "".join(dl.encode(r) + "\n" for r in report))
    dl.publish(OUT / "counts.json", dl.encode(counts))
    print(counts)


if __name__ == "__main__":
    main(sys.argv[1:])
