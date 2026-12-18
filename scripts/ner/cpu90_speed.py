"""Single-process CPU timing on C200 dev, excluding scoring and file I/O."""
import argparse
import hashlib
import json
import math
import platform
import resource
import statistics
from pathlib import Path
from time import perf_counter

import torch

import cpu90_audit as audit
import cpu90_context as context
import cpu90_text as texts


def measure(rows, predict):
    times, outputs = [], []
    for row in rows:
        t = perf_counter()
        spans = predict(row["text"])
        times.append((perf_counter() - t) * 1000)
        outputs.append(sorted(spans))
    fingerprint = hashlib.sha256(json.dumps(outputs).encode()).hexdigest()
    return {"p50_ms": statistics.median(times),
            "p95_ms": sorted(times)[math.ceil(len(times) * .95) - 1],
            "docs_s": 1000 * len(rows) / sum(times), "sha256": fingerprint}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    t = perf_counter()
    predict, _ = audit.load()
    predictors = {"fast": lambda x: predict(x, "v3_e8"), "v6": predict,
                  "guarded": lambda x: context.extend(x, predict(x))}
    rows = texts.rows_for("c200-dev")
    for run in predictors.values():
        for row in rows[:8]:
            run(row["text"])
    warm = perf_counter() - t
    results = {name: [] for name in predictors}
    order = list(predictors)
    for _ in predictors:
        for name in order:
            results[name].append(measure(rows, predictors[name]))
        order = order[1:] + order[:1]
    for name, runs in results.items():
        if len({r["sha256"] for r in runs}) != 1:
            raise ValueError(f"Nondeterministic output: {name}")
        print(name, {k: statistics.median(r[k] for r in runs)
                     for k in ("p50_ms", "p95_ms", "docs_s")})
    data = {"rows": len(rows), "split": "c200-dev", "load_and_warm_s_excluding_imports": warm,
            "python": platform.python_version(), "torch": torch.__version__,
            "threads": torch.get_num_threads(), "timings": results,
            "process_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    audit.save(args.out, data)


if __name__ == "__main__":
    main()
