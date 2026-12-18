"""CPU-only, same-LR, same-epoch retrospective study of already trained Micro models on Unseen."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import thread_time_ns

import numpy as np
import torch

import cpu90_audit as audit
import cpu90_images as scores
import cpu90_resample as samples
import micro_eval
import micro_full_eval as full
import micro_prepare as small
import micro_train
import rush_engine
from colab_disputes_train import checkpoint_sha
from cpu90_external_run import sha


def read(path):
    return json.loads(path.read_text())


def labelled(row):
    return {(e["start"], e["end"], e["type"]) for e in row["entities"]}


def measure(rows, predictions):
    total = scores.Scores()
    exact = Counter()
    for r, pred in zip(rows, predictions, strict=True):
        truth = labelled(r)
        total.add([(k, (a, b)) for a, b, k in sorted(truth)],
                  [(k, (a, b)) for a, b, k in sorted(pred)], scores.text_iou)
        exact.update(tp=len(truth & pred), fp=len(pred-truth), fn=len(truth-pred))
    return dict(total.report(), exact=exact)


def load(width, scale):
    root = small.OUT if scale == "pilot" else full.OUT
    manifest = read(root/"manifest.json")
    path = root/f"w{width}.pt"
    digest = checkpoint_sha(path)
    if scale == "pilot":
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["steps"] != 768 or manifest["sha256"] != data["train"] or data["train"] != micro_train.TRAIN_SHA:
            raise ValueError("Unexpected pilot training run")
        spec, = (m for m in data["models"] if m["scaled"] and m["lr"] == .0005)
        steps = data["steps"]
    else:
        spec, meta = full.checkpoint(width, manifest)
        steps = meta["steps"]
    if (spec["width"] != width or spec["lr"] != .0005 or not spec["scaled"]
            or steps != 4*((manifest["rows"]+63)//64)):
        raise ValueError("Unmatched width, learning rate, or number of epochs")
    return micro_eval.load(spec), manifest["labels"], {
        "train_rows": manifest["rows"], "steps": steps, "lr": spec["lr"], "checkpoint_sha256": digest}


def paired(rows, outputs):
    blocks = []
    for i, row in enumerate(rows):
        gold = [(k, (a, b)) for a, b, k in sorted(labelled(row))]
        counts = [samples.counts(gold, [(k, (a, b)) for a, b, k in sorted(pred[i])],
                                 scores.text_iou) for pred in outputs.values()]
        blocks.append((i, row["family"], np.stack(counts)))
    groups = samples.aggregate(blocks, 1)
    sample = samples.draws(groups, np.random.default_rng(samples.SEED))
    result = {"iterations": samples.ITERATIONS, "seed": samples.SEED, "families": len(groups)}
    for a, b in (("pilot-128", "full-128"), ("pilot-256", "full-256"),
                 ("pilot-128", "pilot-256"), ("full-128", "full-256")):
        delta = sample[:, list(outputs).index(b)] - sample[:, list(outputs).index(a)]
        result[b+" minus "+a] = np.quantile(delta, [.025, .975]).tolist()
    return result


def forward_benchmark(models, rows, labels):
    # Compare identical precomputed features in rotating order. Do not score random weights.
    models[512] = micro_train.build(512, True).eval()
    times = {w: [] for w in models}
    widths = list(models)
    for i, row in enumerate(rows[:8]+rows[:144]):
        _, inputs = micro_eval.features(row["text"], labels, True)
        j = i % len(widths)
        for w in widths[j:]+widths[:j]:
            start = thread_time_ns()
            models[w](*inputs)
            elapsed = (thread_time_ns()-start)/1e6
            if i >= 8:
                times[w].append(elapsed)
    return {str(w): {"median_ms": median(t), "p95_ms": float(np.quantile(t, .95)),
                     "trained": w != 512, "parameters": sum(p.numel() for p in models[w].parameters()),
                     "documents": len(t)} for w, t in times.items()}


@torch.inference_mode()
def run(work):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = audit.BASE/"cpu90-16/unseen.jsonl"
    comparison = read(audit.BASE/"cpu90-16/unseen-09-10.json")
    meta = read(work/"manifest.json")
    raw = work/"candidate/text_pred.jsonl"
    inp = work/"input/text_input.jsonl"
    if (sha(data) != meta["datasets"][0]["sha256"] or sha(raw) != meta["arms"]["candidate"]["sha256"]
            or sha(inp) != meta["inputs_sha256"] or meta["arms"]["candidate"]["image"] != comparison["arms"]["candidate"]["image_id"]):
        raise ValueError("Input or image mismatch")
    rows = list(map(json.loads, data.read_text().splitlines()))
    base = []
    for i, (row, source, answer) in enumerate(zip(rows, map(json.loads, inp.read_text().splitlines()),
                                                 map(json.loads, raw.read_text().splitlines()), strict=True), 1):
        if source != {"id": str(i), "text": row["text"]} or answer["id"] != str(i):
            raise ValueError("Replay order mismatch")
        base.append(labelled(answer))
    result = {"source_sha256": sha(Path(__file__)), "dataset_sha256": sha(data),
              "cpu90_10": measure(rows, base), "models": {}, "device": "cpu", "threads": 1,
              "timing": "Median thread CPU ms for one text, including features and decoding, 8 warmups"}
    if abs(result["cpu90_10"]["Q_active"] - comparison["arms"]["candidate"]["text"]["Q_active"]) > 1e-10:
        raise ValueError("Different text baseline")
    full_union = [set() for _ in rows]
    outputs, trained = {}, {}
    for width in (128, 256):
        for size in ("pilot", "full"):
            model, labels, info = load(width, size)
            durations, proposals, merged, perfect = [], [], [], []
            for row in rows[:8]:
                full.proposals(model, labels, row["text"])
            for i, (row, frozen) in enumerate(zip(rows, base, strict=True)):
                start = thread_time_ns()
                extra = full.proposals(model, labels, row["text"])
                durations.append((thread_time_ns()-start)/1e6)
                proposals.append(set(extra))
                all_free = {s for s in extra if not rush_engine._overlaps(s, frozen)}
                merged.append(frozen | all_free)
                perfect.append(frozen | (all_free & labelled(row)))
                if size == "full":
                    full_union[i].update(all_free)
            key = f"{size}-{width}"
            outputs[key] = proposals
            if size == "full":
                trained[width] = model
            result["models"][key] = dict(info, parameters=sum(p.numel() for p in model.parameters()),
                                         cpu_ms=median(durations), standalone=measure(rows, proposals),
                                         add_all_nonoverlapping=measure(rows, merged),
                                         oracle_exact_additions=measure(rows, perfect))
            print(key, result["models"][key], flush=True)
    result["oracle_both_full"] = measure(rows, [b | (u & labelled(r)) for r, b, u in zip(rows, base, full_union, strict=True)])
    result["paired_family_q_delta_95"] = paired(rows, outputs)
    result["forward_only_batch_one"] = forward_benchmark(trained, rows, labels)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit.save(args.out, run(args.work))
