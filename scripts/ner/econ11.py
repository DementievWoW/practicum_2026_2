"""ECON-11: aggregate dual-v2 agreement and nonidentifiable binary DS fits."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "experiments" / "ner"
REPORT = BASE / "econ" / "11.json"
RATERS = ("luna", "sol")
INITIALIZATIONS = [
    {"prevalence": 0.5, "sensitivity": [0.9, 0.9], "specificity": [0.9, 0.9]},
    {"prevalence": 0.3, "sensitivity": [0.95, 0.65], "specificity": [0.65, 0.95]},
    {"prevalence": 0.7, "sensitivity": [0.65, 0.95], "specificity": [0.95, 0.65]},
]


def collect_aggregates():
    """Use only dual-v2 packets/answers; retain counts, never individual outputs."""
    import dual_label as dl

    previous = dl.OUT
    counts = Counter()
    presence = [[0, 0], [0, 0]]
    try:
        dl.OUT = BASE / "dual-v2"
        manifest = json.loads((dl.OUT / "manifest.json").read_text(encoding="utf-8"))
        if len(manifest) != 176 or len({meta["batch"] for meta in manifest}) != 176:
            raise ValueError("Expected exactly 176 distinct dual-v2 batches")
        labels = list(dl.extended_schema())
        for meta in manifest:
            try:
                rows = dl.packet(meta)
                answers = [dl.answers(meta, role, rows, labels=labels) for role in RATERS]
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                raise ValueError("Packet or answer validation failed; record details suppressed") from None
            counts["documents"] += len(rows)
            for role, records in zip(RATERS, answers, strict=True):
                counts[f"missing_{role}"] += len(rows.keys() - records.keys())
                counts[f"invalid_{role}"] += sum("invalid" in record for record in records.values())
                counts[f"review_noted_{role}"] += sum(bool(record.get("review")) for record in records.values())
            for identity in rows:
                if any(identity not in records or "invalid" in records[identity] for records in answers):
                    continue
                spans = [{(entity["start"], entity["end"], entity["type"])
                          for entity in records[identity]["entities"]} for records in answers]
                first, second = spans
                counts["paired_documents"] += 1
                counts["spans_luna"] += len(first)
                counts["spans_sol"] += len(second)
                counts["shared_exact_spans"] += len(first & second)
                counts["equal_span_set_documents"] += first == second
                presence[int(bool(first))][int(bool(second))] += 1
        if any(counts[f"{kind}_{role}"] for role in RATERS for kind in ("missing", "invalid")):
            raise ValueError("Incomplete or invalid annotations; refusing partial aggregate analysis")
        if not counts["documents"] or counts["paired_documents"] != counts["documents"]:
            raise ValueError("Expected complete paired annotations")
        return {"batches": len(manifest), "label_count": len(labels),
                "counts": dict(counts), "presence_table": presence}
    finally:
        dl.OUT = previous


def agreement(aggregates):
    counts, table = aggregates["counts"], aggregates["presence_table"]
    n = sum(map(sum, table))
    first_positive = sum(table[1])
    second_positive = table[0][1] + table[1][1]
    observed = (table[0][0] + table[1][1]) / n
    expected = ((n - first_positive) * (n - second_positive) + first_positive * second_positive) / n ** 2
    total_spans = counts["spans_luna"] + counts["spans_sol"]
    return {
        "exact_spans": {
            "definition": "Symmetric typed exact-span micro agreement, not accuracy against truth",
            "luna": counts["spans_luna"], "sol": counts["spans_sol"],
            "intersection": counts["shared_exact_spans"],
            "f1": 2 * counts["shared_exact_spans"] / total_spans if total_spans else 1.0,
            "equal_span_set_documents": counts["equal_span_set_documents"],
            "equal_span_set_fraction": counts["equal_span_set_documents"] / n,
        },
        "presence": {
            "definition": "Any decoded span in the document, across the extended schema",
            "table_rows": "luna absent,present", "table_columns": "sol absent,present",
            "table": table, "documents": n,
            "positive_fraction": {"luna": first_positive / n, "sol": second_positive / n},
            "observed_agreement": observed, "chance_agreement": expected,
            "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
            "kappa_undefined_when": "Both marginals are the same constant",
        },
    }


def expectation(table, prevalence, sensitivity, specificity):
    """Four-pattern E step; no per-document latent labels are materialized."""
    posterior, likelihood, observed = {}, 0.0, [[0.0, 0.0], [0.0, 0.0]]
    for first in (0, 1):
        for second in (0, 1):
            votes = (first, second)
            log_positive = math.log(prevalence)
            log_negative = math.log1p(-prevalence)
            for rater, vote in enumerate(votes):
                log_positive += math.log(sensitivity[rater] if vote else 1 - sensitivity[rater])
                log_negative += math.log(1 - specificity[rater] if vote else specificity[rater])
            maximum = max(log_positive, log_negative)
            log_total = maximum + math.log(math.exp(log_positive - maximum) + math.exp(log_negative - maximum))
            posterior[first, second] = math.exp(log_positive - log_total)
            observed[first][second] = math.exp(log_total)
            likelihood += table[first][second] * log_total
    return posterior, likelihood, observed


def dawid_skene(table, initialization, tolerance=1e-10, max_iter=20000):
    """Unsupervised two-rater binary EM; no truth, priors, or relabeling."""
    # При двух разметчиках наблюдаемых степеней свободы меньше числа параметров модели.
    n = sum(map(sum, table))
    if not n:
        raise ValueError("Expected a nonempty binary presence table")
    clip = lambda value: max(1e-9, min(1 - 1e-9, value))
    prevalence = clip(initialization["prevalence"])
    sensitivity = list(map(clip, initialization["sensitivity"]))
    specificity = list(map(clip, initialization["specificity"]))
    converged = False
    for iteration in range(1, max_iter + 1):
        posterior, _, _ = expectation(table, prevalence, sensitivity, specificity)
        positive = sum(table[a][b] * posterior[a, b] for a in (0, 1) for b in (0, 1))
        negative = n - positive
        new_sensitivity, new_specificity = [], []
        for rater in range(2):
            new_sensitivity.append(clip(sum(
                table[a][b] * posterior[a, b] * (a, b)[rater]
                for a in (0, 1) for b in (0, 1)) / max(positive, 1e-12)))
            new_specificity.append(clip(sum(
                table[a][b] * (1 - posterior[a, b]) * (1 - (a, b)[rater])
                for a in (0, 1) for b in (0, 1)) / max(negative, 1e-12)))
        updated = [clip(positive / n), *new_sensitivity, *new_specificity]
        delta = max(abs(a - b) for a, b in zip(updated, [prevalence, *sensitivity, *specificity], strict=True))
        prevalence, sensitivity, specificity = updated[0], updated[1:3], updated[3:5]
        if delta < tolerance:
            converged = True
            break
    _, likelihood, predicted = expectation(table, prevalence, sensitivity, specificity)
    return {"initialization": initialization, "iterations": iteration, "converged": converged,
            "parameter_delta": delta, "prevalence": prevalence,
            "sensitivity": dict(zip(RATERS, sensitivity, strict=True)),
            "specificity": dict(zip(RATERS, specificity, strict=True)),
            "log_likelihood": likelihood, "predicted_presence_probabilities": predicted,
            "max_observed_probability_error": max(abs(predicted[a][b] - table[a][b] / n)
                                                   for a in (0, 1) for b in (0, 1))}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    aggregates = collect_aggregates()
    # Разные старты показывают неоднозначность параметров, даже при сходимости EM.
    runs = [dawid_skene(aggregates["presence_table"], initial) for initial in INITIALIZATIONS]
    report = {
        "experiment": "ECON-11", "input": "dual-v2 only", "raters": RATERS,
        "batches": aggregates["batches"], "extended_schema_labels": aggregates["label_count"],
        "counts": aggregates["counts"], "agreement": agreement(aggregates),
        "dawid_skene": {"runs": runs, "tolerance": 1e-10, "max_iter": 20000,
                        "prevalence_range": [min(run["prevalence"] for run in runs), max(run["prevalence"] for run in runs)],
                        "log_likelihood_range": [min(run["log_likelihood"] for run in runs), max(run["log_likelihood"] for run in runs)],
                        "observed_degrees_of_freedom": 3, "latent_parameters": 5,
                        "interpretation": "Two raters do not identify prevalence and both confusion matrices. Different initializations can yield different parameters with similar likelihood; convergence is not evidence of accuracy. Latent label switching and conditional-independence assumptions also apply."},
        "policy": "No ground truth, individual posteriors, examples, annotation text, disputed-case access, or relabeling. Review-noted valid answers remain included.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
