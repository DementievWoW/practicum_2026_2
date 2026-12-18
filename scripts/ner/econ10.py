"""ECON-10: exhaustive frozen-decoder source-mask CPU/Q frontier."""

import argparse
import json

import econ03
import econ04
import econ08

REPORT = econ03.OUT / "10.json"
Q_TOLERANCE = 0.005


def mask_sources(mask):
    if not 0 <= mask < 1 << len(econ03.SOURCES):
        raise ValueError("Invalid source mask")
    return tuple(source for i, source in enumerate(econ03.SOURCES) if mask & (1 << i))


def cpu_summary(rows, sources):
    """Sum measured individual warm source times; exclude decoder/router overhead."""
    if not rows:
        raise ValueError("Missing evaluation documents")
    # CPU здесь — сумма измерений отдельных источников, а не сквозное время replay.
    times = [sum(row["timings_ns"][source] for source in sources) / 1e6 for row in rows]
    return {"documents": len(rows), "total_ms": sum(times), "ms_per_doc": sum(times) / len(rows)}


def evaluate_mask(rows, decoder, mask):
    sources = mask_sources(mask)
    predictions = [econ08.predict(row, decoder["scorer"], decoder["reward_model"],
                                  decoder["penalty"], sources) for row in rows]
    return {"mask": mask, "sources": sources, "cpu": cpu_summary(rows, sources),
            **econ04.evaluate(rows, predictions, decoder["official51"])}


def evaluate_masks(rows, decoder):
    """Evaluate every mask, including empty, with the same frozen reward table/penalty."""
    return [evaluate_mask(rows, decoder, mask) for mask in range(1 << len(econ03.SOURCES))]


def direct_baselines(rows, labels):
    """Raw official typed outputs: no ECON-04/08 scoring, threshold, or WIS."""
    labels = set(labels)
    result = {}
    for source in econ03.SOURCES:
        predictions = [{tuple(span) for span in row["predictions"][source] if span[2] in labels}
                       for row in rows]
        result[source] = {"cpu": cpu_summary(rows, (source,)),
                          **econ04.evaluate(rows, predictions, sorted(labels))}
    return result


def pareto_frontier(values):
    """Minimize measured CPU and maximize Q; retain all tied nondominated masks."""
    frontier = []
    for candidate in values:
        # Маска исключается, если другая быстрее и не хуже по Q (или строго лучше по обоим).
        cpu, q = candidate["cpu"]["ms_per_doc"], candidate["Q"]
        dominated = any(
            other["cpu"]["ms_per_doc"] <= cpu and other["Q"] >= q
            and (other["cpu"]["ms_per_doc"] < cpu or other["Q"] > q)
            for other in values
        )
        if not dominated:
            frontier.append(candidate["mask"])
    by_mask = {value["mask"]: value for value in values}
    return sorted(frontier, key=lambda mask: (by_mask[mask]["cpu"]["ms_per_doc"], -by_mask[mask]["Q"], mask))


def select_masks(values, tolerance=Q_TOLERANCE):
    """Dev best Q (ties faster), then fastest within tolerance (ties higher Q)."""
    best = min(values, key=lambda value: (-value["Q"], value["cpu"]["ms_per_doc"], value["mask"]))
    eligible = [value for value in values if value["Q"] >= best["Q"] - tolerance]
    fastest = min(eligible, key=lambda value: (value["cpu"]["ms_per_doc"], -value["Q"], value["mask"]))
    return {"chosen_on": "dev", "best_mask": best["mask"],
            "fastest_near_best_mask": fastest["mask"], "best_dev_Q": best["Q"],
            "q_tolerance": tolerance, "minimum_dev_Q": best["Q"] - tolerance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Evaluate frozen dev-selected masks without reselection")
    args = parser.parse_args()
    if args.final and not REPORT.exists():
        raise FileNotFoundError("--final requires frozen 10.json")
    cache = econ03.load_cache()
    cache_sha = econ03.file_sha256(econ03.CACHE)
    if args.final:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        if report["cache_sha256"] != cache_sha:
            raise ValueError("Frozen candidate cache has changed")
        rows = [row for row in cache if row["split"] == "final"]
        selection = report["selection"]
        masks = sorted({selection["best_mask"], selection["fastest_near_best_mask"]})
        report["final"] = {
            "selection": "Frozen dev masks; no final frontier or reselection",
            "masks": [evaluate_mask(rows, report["decoder"], mask) for mask in masks],
            "direct_baselines": direct_baselines(rows, report["decoder"]["official51"]),
        }
    else:
        path = econ03.OUT / "08.json"
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if frozen["cache_sha256"] != cache_sha:
            raise ValueError("ECON-08 decoder refers to a different candidate cache")
        decoder = {key: frozen[key] for key in ("scorer", "reward_model", "penalty", "official51")}
        rows = [row for row in cache if row["split"] == "dev"]
        values = evaluate_masks(rows, decoder)
        report = {
            "experiment": "ECON-10", "inputs": ["cache.jsonl", "08.json"],
            "cache_sha256": cache_sha, "decoder_sha256": econ03.file_sha256(path),
            "sources": econ03.SOURCES, "mask_encoding": "bit i selects sources[i]",
            "decoder": decoder, "selection": select_masks(values),
            "timing_scope": "Sum of measured warm source CPU ms/doc; excludes decoding overhead, not wall-clock throughput",
            "dev": {"masks": values, "pareto_masks": pareto_frontier(values),
                    "direct_baselines": direct_baselines(rows, decoder["official51"])},
            "final": {"status": "withheld; requires explicit --final"},
        }
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
