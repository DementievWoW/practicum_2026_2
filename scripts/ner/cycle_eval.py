"""Evaluate frozen strict-corpus checkpoints, one CPU thread and one document per call."""

import argparse
import gc
import hashlib
import json
import random
import statistics
from pathlib import Path

import cycle_lex
import pii_rules
import torch
from lex_run import benchmark, metrics
from v3_run import OUT, methods, read

BASE = Path(__file__).resolve().parents[2] / "experiments/ner/cycle"


def get_model(name):
    if name == "rules":
        return lambda text: {
            (e.start, e.end, e.type) for e in pii_rules.select(pii_rules.scan(text))
        }
    if name in ("rules3", "fast"):
        return methods(42, read(OUT / "v3-42.json"))[name]
    kind, n = name.split("-")[:2]
    if kind == "lex":
        return cycle_lex.load(BASE / "lex", int(n), name.endswith("hard"))
    if kind == "crf":
        import cycle_crf

        return cycle_crf.load(BASE / "crf", int(n))
    import cycle_bert

    return cycle_bert.load(BASE / "bert", int(n), kind)


def score(rows, preds, labels):
    result = metrics(rows, preds, labels)
    result["documents"] = len(rows)
    result["supported"] = sum(
        g > 0 for g, _, _ in result["counts_gold_pred_tp"].values()
    )
    result["fp"] = sum(p - t for _, p, t in result["counts_gold_pred_tp"].values())
    return result


def evaluate(name, data, labels, hashes):
    fn = get_model(name)
    with torch.inference_mode():
        timing = [benchmark(fn, data["dev"]) for _ in range(3)]
        median = {k: statistics.median(m[k] for m in timing) for k in timing[0]}
        result = {"files": hashes, "timing": timing, "median": median}
        for split, rows in data.items():
            preds = [fn(row["text"]) for row in rows]
            subsets = {split: list(range(len(rows)))}
            if split == "holdout":
                for lang in ("ru", "en"):
                    subsets[lang] = [
                        i for i, r in enumerate(rows) if r["language"] == lang
                    ]
                for src in sorted({r["id"].split(":")[0] for r in rows}):
                    subsets["src_" + src] = [
                        i for i, r in enumerate(rows) if r["id"].startswith(src + ":")
                    ]
            for key, indices in subsets.items():
                if not indices:
                    continue
                sub = [rows[i] for i in indices]
                out = [preds[i] for i in indices]
                result[key] = {
                    str(n): score(sub, out, labels[:n])
                    for n in ([51, 70] if "-70" in name else [51])
                }
        print(
            name,
            round(median["docs_s"], 2),
            {k: round(result[k]["51"]["macro"], 4) for k in data},
            flush=True,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    labels = list(read(BASE / "data/labels.json").values())
    assert len(labels) == 70
    data = {}
    hashes = {}
    for split in ("train", "dev", "holdout", "mixed"):
        path = (
            BASE / "mixed.jsonl" if split == "mixed" else BASE / f"data/{split}.jsonl"
        )
        raw = path.read_bytes()
        hashes[split] = hashlib.sha256(raw).hexdigest()
        rows = list(map(json.loads, raw.splitlines()))
        random.Random(42).shuffle(rows)
        data[split] = rows[:1024] if split in ("train", "dev") else rows
    norm = lambda s: " ".join(s.casefold().split())
    known = {
        norm(json.loads(line)["text"])
        for s in ("train", "dev", "holdout")
        for line in (BASE / "data" / f"{s}.jsonl").read_text().splitlines()
    }
    if any(norm(r["text"]) in known for r in data["mixed"]):
        raise ValueError("Mixed control overlaps the source")
    dest = BASE / "eval"
    dest.mkdir(exist_ok=True)
    for name in args.models:
        res = evaluate(name, data, labels, hashes)
        (dest / f"{name}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2)
        )
        gc.collect()


if __name__ == "__main__":
    main()
