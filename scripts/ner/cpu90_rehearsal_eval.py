"""Measure nine CPU updates at the same frozen 10 operating point."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import torch

import c200_train
import cpu90_runtime
from cpu90_images import Scores, text_iou
from cpu90_rehearsal import OUT, SOURCE, digest, rows

SPLITS = {"unseen": "16/unseen", "cross": "15/cross", "balanced": "12/balanced",
          "contrast": "12/contrast", "diverse": "12/diverse", "pilot_fit": "19/pilot"}


def encoded(spans):
    return [(kind, (a, b)) for a, b, kind in sorted(spans)]


def gold(row, categories):
    return {(e["start"], e["end"], e["type"]) for e in row["entities"] if e["type"] in categories}


@torch.inference_mode()
def measure(job):
    name, path, scratch = job
    predictor = c200_train.load_sparse(path)
    model = MODEL
    result = {}
    for split, source in SPLITS.items():
        meters = {"sparse": Scores(), "full": Scores()}
        cached = []
        data = OUT.parent / ("cpu90-" + source + ".jsonl")
        for r in rows(data):
            t = r["text"]
            raw = predictor(t)
            model.engine._sparse = lambda s: raw.copy() if s == t else predictor(s)
            output = {(a, b, d["type"]) for a, b, d in model.spans(t)}
            expected = encoded(gold(r, model.categories))
            meters["sparse"].add(expected, encoded(s for s in raw if s[2] in model.categories), text_iou)
            meters["full"].add(expected, encoded(output), text_iou)
            cached.append(sorted(output))
        if scratch:
            (scratch / f"{name}-{split}.json").write_text(json.dumps(cached, ensure_ascii=False))
        result[split] = {k: m.report(details=True) for k, m in meters.items()}
        result[split].update(rows=len(cached), sha256=digest(data))
        print(name, split, *[round(m.report()["Q_active"]*100, 3) for m in meters.values()], flush=True)
    return name, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--reviewed-11b", action="store_true",
                        help="After opening the panel, measure all checkpoints with the 11b fields")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.reviewed_11b:
        SPLITS = {"reviewed": "20/reviewed"}
        if digest(OUT/"reviewed.jsonl") != json.loads((OUT/"reviewed-manifest.json").read_text())["generated_jsonl_sha256"]:
            raise ValueError("Panel mismatch")
    else:
        cpu90_runtime.FIELD_STAGES = ()
    MODEL = cpu90_runtime.Detector()
    jobs = [("base", SOURCE, args.scratch)]
    for file, meta in json.loads((OUT/"checkpoints.json").read_text()).items():
        if digest(OUT/file) != meta["sha"]:
            raise ValueError(file)
        jobs.append((Path(file).stem, OUT/file, args.scratch))
    with mp.get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
        report = dict(pool.map(measure, jobs))
    with args.out.open("x") as f:
        print(json.dumps(report, ensure_ascii=False, indent=2), file=f)
