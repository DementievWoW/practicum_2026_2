"""Local Q51 hybrid ablations on the balance calibration and seen diagnostic splits."""

import argparse
import json
import platform
import time
from functools import partial
from pathlib import Path
from statistics import mean, median

from balance_eval import OUT, n, restricted, s, score, torch, verify_inputs
from balance_train import load_checkpoint

FP_DELTAS = (0, 10, 25, 50)
MODES = ("B7", "additive", "replacement", "agreement")
E8_HASH = "5bf9cc3e19778e22ea447872b84b1b046a017c205a69ff8ebe1397c5d1ffa11a"
SUMMARY = ("Q", "exact_f1", "TP", "FP", "FN", "documents", "empty_fp")


def overlaps(span, others):
    a, b, _ = span
    return any(a < y and x < b for x, y, _ in others)


def decode(mode, rules, scores, threshold):
    if mode == "additive":
        # Filter before WIS so a blocked candidate cannot suppress a free one.
        scores = {span: p for span, p in scores.items() if not overlaps(span, rules)}
    elif mode == "agreement":
        return {span for span in rules if scores.get(span, 0.) > threshold}
    elif mode not in ("B7", "replacement"):
        raise ValueError(f"Unknown mode: {mode}")
    selected = s.s.wis(scores, threshold)
    if mode == "replacement":
        return selected | {span for span in rules if not overlaps(span, selected)}
    return rules | selected if mode == "additive" else selected


def summary(meter):
    metrics = meter.report()
    return {key: metrics[key] for key in SUMMARY}


def sweep(rows, raw, model_scores, mode):
    meters = {t: s.Metrics(n.LABELS) for t in s.GRID}
    for row, rules, scores in zip(rows, raw, model_scores, strict=True):
        for threshold, meter in meters.items():
            meter.add(row, decode(mode, rules, scores, threshold))
    return [{"threshold": t, **summary(meter)} for t, meter in meters.items()]


def select_budget(grid, cap):
    return max((point for point in grid if point["FP"] <= cap),
               key=lambda p: (p["Q"], p["exact_f1"], -p["FP"], p["threshold"]))


def select_legacy(grid):
    # Same objective and tie breaks as balance_eval.calibrate.
    return max(grid, key=lambda p: (p["Q"] - .05 * p["FP"] / p["documents"],
                                    p["exact_f1"], p["threshold"]))


def calibrate(rows, foundations, model):
    rules = [foundations["no_e8"].raw(row["text"]) for row in rows]
    meter = s.Metrics(n.LABELS)
    for row, spans in zip(rows, rules, strict=True):
        meter.add(row, spans)
    baseline = summary(meter)
    caps = {f"+{delta}": baseline["FP"] + delta for delta in FP_DELTAS}
    arms = []
    grids = {}
    for source, foundation in foundations.items():
        grids[source] = {}
        for offsets in (False, True):
            scores = [model_scores(row["text"], foundation, model, offsets) for row in rows]
            grids[source][str(int(offsets))] = branch = {}
            for mode in MODES:
                grid = branch[mode] = sweep(rows, rules, scores, mode)
                common = {"source": source, "offsets": offsets, "mode": mode}
                if mode == "B7":
                    threshold = select_legacy(grids[source]["0"][mode])["threshold"]
                    point = next(p for p in grid if p["threshold"] == threshold)
                    arms.append({**common, "policy": "legacy", "calibration": point})
                for budget, cap in caps.items():
                    arms.append({**common, "policy": budget,
                                 "calibration": select_budget(grid, cap)})
    return {"rules": baseline, "fp_caps": caps, "grids": grids, "arms": arms}


def model_scores(text, foundation, model, offsets):
    return restricted(score(text, foundation, model, offsets), n.LABELS)


def predict(text, foundation, model, mode, offsets, threshold):
    rules = foundation.raw(text) if mode != "B7" else set()
    return decode(mode, rules, model_scores(text, foundation, model, offsets), threshold)


def measure(rows, predictor):
    meter = s.Metrics(n.LABELS)
    for row in rows[:8]:
        predictor(row["text"])
    wall, cpu = [], []
    for row in rows:
        started = time.perf_counter_ns()
        process = time.process_time_ns()
        spans = predictor(row["text"])
        cpu.append((time.process_time_ns() - process) / 1e6)
        wall.append((time.perf_counter_ns() - started) / 1e6)
        meter.add(row, spans)
    return {**meter.report(), "mean_cpu_ms": mean(cpu), "p50_wall_ms": median(wall),
            "p95_wall_ms": sorted(wall)[(95 * len(wall) + 99) // 100 - 1],
            "docs_s": 1000 / mean(wall)}


def foundations_with_e8(path):
    from lex_run import Lex
    from lex_speed import compact

    if s.file_hash(path) != E8_HASH:
        raise ValueError("Unverified pilot CRF")
    pilot = Lex(8).eval()
    pilot.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["weights"])
    foundation = s.Foundation()
    foundation.crf = compact(pilot)[0]
    return {"no_e8": s.Foundation(), "e8": foundation}


def load_rows(path):
    rows = n.rows(path)
    for row in rows:
        for entity in row["entities"]:
            if "type" not in entity:
                entity["type"] = entity["label"]
    return rows


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "hybrid-report.json",
                        help="New JSON report path inside the balance directory")
    args = parser.parse_args()
    output = args.output.resolve()
    frozen_path = output.with_suffix(".calibration.json")
    if output.parent != OUT.resolve() or output.suffix != ".json":
        parser.error("--output must be a JSON path inside the balance directory")
    if output.exists() or frozen_path.exists():
        parser.error("Report or calibration file already exists; choose a new --output")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cal_path, final_path = OUT / "calibration.jsonl", OUT / "final.jsonl"
    checkpoint = OUT / "B7/model.pt"
    e8_path = s.ROOT / "experiments/ner/lex-pilot/E8.pt"
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    cal_sha = s.file_hash(cal_path)
    if cal_sha != manifest["outputs"][cal_path.name]["sha256"]:
        raise ValueError("Calibration differs from the balance manifest")
    cal_raw = load_rows(cal_path)
    model, meta = load_checkpoint(checkpoint)
    if meta["arm"] != "B7" or meta["types"] != n.TYPES:
        raise ValueError("Unexpected B7 checkpoint metadata")
    foundations = foundations_with_e8(e8_path)
    cal = [s.project(row, n.LABELS, n.ALL) for row in cal_raw]
    frozen = calibrate(cal, foundations, model)
    provenance = {"calibration_sha": cal_sha, "train_sha": meta["train"],
                  "b7_sha": s.file_hash(checkpoint), "e8_sha": E8_HASH,
                  "script_sha": s.file_hash(__file__)}
    save(frozen_path, {**provenance, **frozen,
                       "budget_selection": "max (Q, exact F1, -FP, threshold) under cap per arm",
                       "legacy_selection": "balance_eval objective on offsets off, reused for on"})
    print(f"Frozen calibration: {frozen_path.name}; FP caps: {frozen['fp_caps']}", flush=True)

    final_sha = s.file_hash(final_path)
    if final_sha != manifest["outputs"][final_path.name]["sha256"]:
        raise ValueError("Final differs from the balance manifest")
    final_raw = load_rows(final_path)
    if verify_inputs(cal_raw, final_raw) != meta["train"]:
        raise ValueError("B7 has unexpected training split")
    final = [s.project(row, n.LABELS, n.ALL) for row in final_raw]
    baseline = measure(final, foundations["no_e8"].raw)
    print("rules", *(round(baseline[k], 4) for k in ("Q", "exact_f1", "FP", "p50_wall_ms")),
          flush=True)
    evaluated = {}
    arms = []
    for arm in frozen["arms"]:
        source, offsets, mode = (arm[k] for k in ("source", "offsets", "mode"))
        threshold = arm["calibration"]["threshold"]
        key = f"{source}/{int(offsets)}/{mode}/{threshold:g}"
        if key not in evaluated:
            predictor = partial(predict, foundation=foundations[source], model=model,
                                mode=mode, offsets=offsets, threshold=threshold)
            result = evaluated[key] = measure(final, predictor)
            print(key, *(round(result[k], 4) for k in ("Q", "exact_f1", "FP", "p50_wall_ms")),
                  flush=True)
        arms.append({**arm, "evaluation_key": key})
    save(output, {**provenance, "final_sha": final_sha,
                  "final_status": "previously seen synthetic diagnostic, not a fresh holdout",
                  "calibration_artifact": frozen_path.name,
                  "calibration_artifact_sha": s.file_hash(frozen_path),
                  "fp_caps": frozen["fp_caps"], "rules_calibration": frozen["rules"],
                  "cpu": {"machine": platform.machine(), "torch": str(torch.__version__),
                          "torch_threads": torch.get_num_threads(),
                          "torch_interop_threads": torch.get_num_interop_threads(),
                          "warmup_docs": 8, "timing": "uncached single-document prediction only"},
                  "rules_final": baseline, "arms": arms, "final_by_key": evaluated})
    print(f"Diagnostic report: {output}", flush=True)


if __name__ == "__main__":
    main()
