"""CPU replay of the full Micro study. Both controls have been seen previously."""

import json
import math
import time
from statistics import median

import c200_train
import joblib
import micro_eval
import micro_full
import paired_v3_train as paired
import rush_engine
import scraber80
import tcn
import torch
import v6_restore
from colab_disputes_train import checkpoint_sha

OUT = micro_full.OUT
OFFICIAL, ALL = scraber80.inventory()
GRID = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0)


def load_rows(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    for row in rows:
        for e in row["entities"]:
            if "type" not in e:
                e["type"] = e["label"]
    return [scraber80.project(row, OFFICIAL, ALL) for row in rows]


def checkpoint(width, manifest):
    path = OUT / f"w{width}.pt"
    checksum = checkpoint_sha(path)
    data = torch.load(path, weights_only=True, map_location="cpu")
    spec = data["spec"]
    if (
        data["train"] != manifest["sha256"]
        or data["rows"] != micro_full.COUNT
        or data["steps"] != 4 * math.ceil(micro_full.COUNT / 64)
        or spec["width"] != width
        or not spec["scaled"]
        or spec["lr"] != micro_full.LR
        or not all(torch.isfinite(t).all() for t in spec["state"].values())
    ):
        raise ValueError(f"Unexpected checkpoint {width}")
    meta = {k: v for k, v in data.items() if k != "spec"}
    meta.update({k: v for k, v in spec.items() if k != "state"}, sha256=checksum)
    return spec, meta


@torch.inference_mode()
def proposals(model, labels, text):
    offsets, inputs = micro_eval.features(text, labels, True)
    logits, _ = model(*inputs)
    # Use the weakest BIO token as a ranking signal, not a calibrated probability.
    confidence, tags = logits[0].softmax(-1).max(-1)
    return {
        (offsets[a][0], offsets[b - 1][1], labels[k]): float(confidence[a:b].min())
        for a, b, k in tcn.spans(tags.tolist())
        if labels[k] in OFFICIAL
    }


def calibrate(rows, cached):
    meters = {t: scraber80.Metrics(OFFICIAL) for t in GRID}
    for row, (base, extra) in zip(rows, cached, strict=True):
        for threshold, meter in meters.items():
            meter.add(row, rush_engine.select(base, extra, threshold))
    grid = {
        t: {k: v for k, v in m.report().items() if k != "per_class"}
        for t, m in meters.items()
    }
    limit = grid[1.0]["FP"] + 10
    best = max(
        (t for t in GRID if grid[t]["FP"] <= limit),
        key=lambda t: (grid[t]["Q"], grid[t]["exact_f1"], -grid[t]["FP"], t),
    )
    return {"grid": grid, "threshold": best, "fp_limit": limit}


def evaluate(rows, baseline, model=None, labels=None, threshold=1.0):
    times = []
    meter = scraber80.Metrics(OFFICIAL)
    eligible = added = 0
    for i, row in enumerate(rows[:8] + rows):
        text = row["text"]
        start = time.perf_counter_ns()
        base = baseline(text)
        extra = proposals(model, labels, text) if model is not None else {}
        pred = rush_engine.select(base, extra, threshold) if extra else base
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i < 8:
            continue
        times.append(elapsed)
        if not base <= pred:
            raise ValueError("Lost protected prediction")
        gold = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
        eligible += sum(not rush_engine._overlaps(k, base) for k in gold & extra.keys())
        added += len((pred - base) & gold)
        meter.add(row, pred)
    return {
        **meter.report(),
        "compatible_tp": eligible,
        "added_tp": added,
        "p50": median(times),
        "p95": sorted(times)[math.ceil(0.95 * len(times)) - 1],
    }


def main():
    torch.set_num_threads(1)
    manifest = json.loads((OUT / "manifest.json").read_text())
    if (
        manifest["source"] != paired.TRAIN_SHA
        or paired.file_hash(paired.C200 / "train.jsonl") != paired.TRAIN_SHA
        or paired.file_hash(OUT / "train.pt") != manifest["sha256"]
    ):
        raise ValueError("Training data changed")
    labels = manifest["labels"]
    files = {
        "cal": paired.C200 / "cal.jsonl",
        "dev": paired.C200 / "dev.jsonl",
        "c200": paired.C200 / "blind.jsonl",
        "roadmap": OUT.parent / "roadmap/controls/final.jsonl",
    }
    seen = {
        scraber80.text_hash(json.loads(l)["text"])
        for l in (paired.C200 / "train.jsonl").open()
    }

    def checked(split):
        rows = load_rows(files[split])
        keys = {scraber80.text_hash(r["text"]) for r in rows}
        if keys & seen or len(keys) != len(rows):
            raise ValueError("Exact text overlap: " + split)
        seen.update(keys)
        return rows

    engine = c200_train.load_engine()
    verifier = joblib.load(paired.C200 / "verifier.joblib")

    def baseline(text):
        return v6_restore.predict(
            text,
            engine,
            verifier,
            OFFICIAL,
            v6_restore.ORIGINAL_THRESHOLDS,
            "integration",
        )

    cal = checked("cal")
    config = {"files": {k: paired.file_hash(p) for k, p in files.items()}, "models": {}}
    models = {}
    for w in (128, 256):
        spec, meta = checkpoint(w, manifest)
        model = micro_eval.load(spec)
        models[w] = (model, spec)
        meta["selection"] = calibrate(
            cal,
            [(baseline(r["text"]), proposals(model, labels, r["text"])) for r in cal],
        )
        config["models"][w] = meta
    with (OUT / "frozen.json").open("x") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
    results = {}
    for name in ("dev", "c200", "roadmap"):
        rows = checked(name)
        metrics = {"v6": evaluate(rows, baseline)}
        if name == "c200" and (
            metrics["v6"]["TP"],
            metrics["v6"]["FP"],
            metrics["v6"]["FN"],
        ) != (227, 15, 79):
            raise ValueError("Historical diagnostic mismatch")
        for w, (model, spec) in models.items():
            threshold = config["models"][w]["selection"]["threshold"]
            metrics[str(w)] = micro_eval.measure(model, rows, labels)
            metrics[f"v6+{w}"] = evaluate(rows, baseline, model, labels, threshold)
            if name == "c200":
                metrics[f"{w}-int8"] = micro_eval.measure(
                    micro_eval.load(spec, True), rows, labels
                )
                metrics[f"{w}-no-rules"] = micro_eval.measure(
                    model, rows, labels, False
                )
        print(
            name,
            [
                (k, round(v["Q"], 4), v["TP"], v["FP"], round(v["p95"], 2))
                for k, v in metrics.items()
            ],
            flush=True,
        )
        results[name] = metrics
    with (OUT / "results.json").open("x") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
