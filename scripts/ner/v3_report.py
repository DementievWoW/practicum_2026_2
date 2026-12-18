"""Summarize frozen V3 predictions without rerunning or fitting the detector."""

import json
from pathlib import Path
from statistics import mean, median

OUT = Path(__file__).resolve().parents[2] / "experiments/ner/v3-results"


def summarize(results):
    report = {}
    for route in results[0]:
        runs = [r[route] for r in results]
        values = [r["counts_gold_pred_tp"] for r in runs]
        by_class = {}
        for label in sorted(values[0]):
            gold, pred, tp = (mean(v[label][i] for v in values) for i in range(3))
            errors = {"gold": gold, "tp": tp, "fp": pred - tp, "fn": gold - tp}
            if "raw" in runs[0]:
                raw, eligible = (
                    mean(r[s][label][2] for r in runs) for s in ("raw", "eligible")
                )
                if not gold >= raw >= eligible >= tp:
                    raise ValueError(
                        f"Inconsistent exact match counts: {route} {label}"
                    )
                errors.update(
                    no_exact_candidate=gold - raw,
                    filtered=raw - eligible,
                    rejected=eligible - tp,
                )
            by_class[label] = errors
        timing = [m for r in runs for m in r["cpu"]]
        report[route] = {
            "means": {
                key: mean(r[key] for r in runs)
                for key in ("macro", "q_supported", "empty_fp")
            },
            "timing_median": {
                key: median(m[key] for m in timing)
                for key in ("docs_s", "p50_ms", "p95_ms")
            },
            "counts_mean": {
                key: sum(c[key] for c in by_class.values())
                for key in next(iter(by_class.values()))
            },
            "by_class": by_class,
        }
    return report


if __name__ == "__main__":
    results = [
        json.loads((OUT / f"blind-{s}.json").read_text()) for s in (42, 137, 431)
    ]
    (OUT / "summary.json").write_text(
        json.dumps(summarize(results), ensure_ascii=False, indent=2)
    )
