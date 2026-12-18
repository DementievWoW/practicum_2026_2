"""ECON-12: exact MILP versus WIS on identical frozen ECON-08 utilities."""

import argparse
import itertools
import json
import math
from time import perf_counter_ns

import econ03
import econ04
import econ08

REPORT = econ03.OUT / "12.json"
ABS_TOL = 1e-8
REL_TOL = 1e-8


def utility_weights(row, decoder, sources=None):
    scores = econ08.candidate_scores(row, decoder["scorer"], sources)
    expected = econ08.expected_values(scores, decoder["reward_model"])
    return {span: reward - decoder["penalty"] * risk for span, (reward, risk) in expected.items()}


def intersects(first, second):
    return first[0] < second[1] and second[0] < first[1]


def feasible(selected):
    spans = sorted(selected)
    return all(not intersects(first, second) for first, second in itertools.pairwise(spans))


def objective(weights, selected):
    return math.fsum(weights[span] for span in selected)


def solve_wis(weights):
    return econ04.nonoverlap(weights, 0.0)


def solve_milp(weights):
    """Binary span variables; x_i+x_j<=1 for every half-open overlap pair."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    spans = sorted(weights)
    if not spans:
        return set(), {"status": 0, "constraints": 0, "mip_gap": 0.0}
    values = np.asarray([weights[span] for span in spans], dtype=float)
    if not np.isfinite(values).all() or any(a >= b for a, b, _ in spans):
        raise ValueError("Expected finite weights and nonempty intervals")
    row_indices, columns = [], []
    count = 0
    # Ограничения строятся только для пересекающихся пар интервалов; касания допустимы.
    for i, first in enumerate(spans):
        for j in range(i + 1, len(spans)):
            if spans[j][0] >= first[1]:
                break
            if intersects(first, spans[j]):
                row_indices.extend((count, count))
                columns.extend((i, j))
                count += 1
    constraints = None
    if count:
        matrix = coo_matrix((np.ones(len(columns)), (row_indices, columns)),
                            shape=(count, len(spans))).tocsc()
        constraints = LinearConstraint(matrix, -np.inf, np.ones(count))
    result = milp(-values, integrality=np.ones(len(spans)), bounds=Bounds(0, 1),
                  constraints=constraints, options={"mip_rel_gap": 0.0, "presolve": True})
    if not result.success or result.x is None:
        raise RuntimeError(f"MILP did not certify optimality (status {result.status})")
    selected = {span for span, value in zip(spans, result.x, strict=True) if value > 0.5}
    return selected, {"status": int(result.status), "constraints": count,
                      "mip_gap": float(getattr(result, "mip_gap", 0.0) or 0.0)}


def compare_weights(weights):
    """Time complete solve calls, including MILP constraint construction."""
    started = perf_counter_ns()
    wis = solve_wis(weights)
    wis_ns = perf_counter_ns() - started
    started = perf_counter_ns()
    milp, solver = solve_milp(weights)
    milp_ns = perf_counter_ns() - started
    wis_value, milp_value = objective(weights, wis), objective(weights, milp)
    # Сравнение проверяет совпадение оптимальных значений, не требуя одинаковых наборов при ничьей.
    if not feasible(wis) or not feasible(milp):
        raise AssertionError("Solver returned intersecting intervals")
    gap = abs(milp_value - wis_value)
    if gap > ABS_TOL + REL_TOL * max(abs(wis_value), abs(milp_value)):
        raise AssertionError("MILP/WIS objective mismatch")
    return {"wis": wis, "milp": milp, "wis_objective": wis_value, "milp_objective": milp_value,
            "candidate_count": len(weights),
            "absolute_gap": gap, "relative_gap": gap / max(1.0, abs(milp_value)),
            "wis_ns": wis_ns, "milp_ns": milp_ns, "solver": solver}


def overlap_fixture():
    """Synthetic: two touching short intervals beat the individually best long span."""
    weights = {(0, 6, "A"): 1.0, (0, 3, "A"): 0.6, (3, 6, "A"): 0.6,
               (0, 3, "B"): 0.55, (2, 5, "B"): 0.8,
               (6, 8, "A"): -0.5, (8, 9, "B"): 0.2}
    result = compare_weights(weights)
    if not math.isclose(result["wis_objective"], 1.4, abs_tol=ABS_TOL):
        raise AssertionError("Nontrivial overlap fixture failed")
    return {"synthetic": True, "weights": [[*span, weight] for span, weight in sorted(weights.items())],
            **{key: value for key, value in result.items() if key not in ("wis", "milp")},
            "wis": sorted(result["wis"]), "milp": sorted(result["milp"])}


def timing_summary(values):
    import numpy as np

    return {"total_ms": sum(values) / 1e6, "mean_ms": float(np.mean(values)) / 1e6,
            "p50_ms": float(np.percentile(values, 50)) / 1e6,
            "p95_ms": float(np.percentile(values, 95)) / 1e6}


def evaluate(rows, decoder, split="dev", sources=None):
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError("Missing evaluation documents")
    wis_predictions, milp_predictions, comparisons = [], [], []
    for row in selected:
        result = compare_weights(utility_weights(row, decoder, sources))
        wis_predictions.append(result["wis"])
        milp_predictions.append(result["milp"])
        comparisons.append(result)
    return {
        "documents": len(selected), "candidate_count": sum(item["candidate_count"] for item in comparisons),
        "max_absolute_objective_gap": max(item["absolute_gap"] for item in comparisons),
        "max_relative_objective_gap": max(item["relative_gap"] for item in comparisons),
        "different_optimal_span_sets": sum(item["wis"] != item["milp"] for item in comparisons),
        "max_overlap_constraints": max(item["solver"]["constraints"] for item in comparisons),
        "wis": {"objective_sum": math.fsum(item["wis_objective"] for item in comparisons),
                "wall": timing_summary([item["wis_ns"] for item in comparisons]),
                "metrics": econ04.evaluate(selected, wis_predictions, decoder["official51"])},
        "milp": {"objective_sum": math.fsum(item["milp_objective"] for item in comparisons),
                 "wall": timing_summary([item["milp_ns"] for item in comparisons]),
                 "metrics": econ04.evaluate(selected, milp_predictions, decoder["official51"])},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Compare final with the frozen decoder; no reselection")
    args = parser.parse_args()
    if args.final and not REPORT.exists():
        raise FileNotFoundError("--final requires frozen 12.json")
    rows = econ03.load_cache()
    cache_sha = econ03.file_sha256(econ03.CACHE)
    if args.final:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        if report["cache_sha256"] != cache_sha:
            raise ValueError("Frozen candidate cache has changed")
    else:
        path = econ03.OUT / "08.json"
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if frozen["cache_sha256"] != cache_sha:
            raise ValueError("ECON-08 decoder refers to a different candidate cache")
        report = {"experiment": "ECON-12", "cache_sha256": cache_sha,
                  "decoder_sha256": econ03.file_sha256(path),
                  "decoder": {key: frozen[key] for key in ("scorer", "reward_model", "penalty", "official51")},
                  "constraints": "Binary typed-span selection; every half-open intersecting pair has sum <= 1; touching spans allowed",
                  "objective": "Identical frozen ECON-08 expected IoU minus FP penalty times risk",
                  "absolute_tolerance": ABS_TOL, "relative_tolerance": REL_TOL,
                  "fixture": overlap_fixture(),
                  "timing_scope": "perf_counter_ns complete solver call, including MILP construction; fixed WIS-then-MILP order; no model scoring/import/warmup time",
                  "final": {"status": "withheld; requires explicit --final"}}
    # Warm SciPy/HiGHS before measured document solves, also on the --final path.
    overlap_fixture()
    split = "final" if args.final else "dev"
    report[split] = evaluate(rows, report["decoder"], split)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
