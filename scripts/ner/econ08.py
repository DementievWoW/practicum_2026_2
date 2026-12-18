"""ECON-08: calibration-bin expected IoU minus FP-risk interval scheduling."""

import argparse
import json

import econ03
import econ04

REPORT = econ03.OUT / "08.json"
SCORER = econ03.OUT / "04.json"
PENALTIES = [i / 8 for i in range(33)] + [8.0, 16.0]


def source_subset(sources=None):
    """Canonical source order, including the valid empty subset."""
    selected = set(econ03.SOURCES if sources is None else sources)
    if selected - set(econ03.SOURCES):
        raise ValueError("Unknown masked source")
    return tuple(source for source in econ03.SOURCES if source in selected)


def mask_sources(row, sources=None):
    """Return a nonmutating source-masked view; no missing-source model features."""
    selected = set(source_subset(sources))
    return {**row, "predictions": {source: row["predictions"][source] if source in selected else []
                                   for source in econ03.SOURCES}}


def candidate_scores(row, scorer, sources=None):
    """Frozen ECON-04 probability for every retained typed candidate, no threshold."""
    return econ04.score_candidates(mask_sources(row, sources), scorer)


def best_same_type_iou(span, gold):
    a, b, label = span
    best = max((max(0, min(b, y) - max(a, x)) / (max(b, y) - min(a, x))
                for x, y, kind in gold if kind == label), default=0.0)
    return best if best >= 0.5 else 0.0


def bin_index(score, bins):
    if not 0 <= score <= 1:
        raise ValueError("Expected a probability score")
    return min(int(score * bins), bins - 1)


def fit_reward_model(rows, scorer, sources=None, bins=10, smoothing=2.0):
    """Calibration-only bin estimates; FP means no same-type IoU >= .5 match."""
    if bins < 1 or smoothing <= 0:
        raise ValueError("Expected positive bin count and smoothing")
    selected = source_subset(sources)
    counts, rewards, failures = [0] * bins, [0.0] * bins, [0] * bins
    documents = 0
    for row in rows:
        if row["split"] != "calibration":
            continue
        documents += 1
        for span, score in candidate_scores(row, scorer, selected).items():
            index = bin_index(score, bins)
            # Полезность — лучший IoU того же типа; совпадение ниже 0.5 даёт ноль.
            reward = best_same_type_iou(span, row["gold"])
            counts[index] += 1
            rewards[index] += reward
            failures[index] += int(reward == 0)
    if not documents:
        raise ValueError("Missing calibration documents")
    total = sum(counts)
    # An empty subset has no candidates; conservative defaults never emit a span.
    prior_reward = sum(rewards) / total if total else 0.0
    prior_fp = sum(failures) / total if total else 1.0
    return {"sources": selected, "bins": bins, "smoothing": smoothing,
            "calibration_documents": documents, "calibration_candidates": total,
            "prior_iou": prior_reward, "prior_fp_risk": prior_fp,
            "definition": "Best same-type gold IoU if >=0.5 else zero; FP risk is probability of zero reward",
            "estimates": [
                {"lower": i / bins, "upper": (i + 1) / bins, "count": counts[i],
                 "iou_sum": rewards[i], "fp_count": failures[i],
                 "expected_iou": (rewards[i] + smoothing * prior_reward) / (counts[i] + smoothing),
                 "fp_risk": (failures[i] + smoothing * prior_fp) / (counts[i] + smoothing)}
                for i in range(bins)]}


def expected_values(scores, reward_model):
    """Map typed-candidate probabilities to (expected IoU, FP risk)."""
    result = {}
    for span, score in scores.items():
        estimate = reward_model["estimates"][bin_index(score, reward_model["bins"])]
        result[span] = (estimate["expected_iou"], estimate["fp_risk"])
    return result


def decode(expected, penalty):
    """Exact WIS on positive expected IoU minus penalty times FP risk."""
    if penalty < 0:
        raise ValueError("FP penalty must be nonnegative")
    # Штраф за риск ложного срабатывания вычитается из ожидаемой полезности интервала.
    return econ04.nonoverlap({span: reward - penalty * risk
                             for span, (reward, risk) in expected.items()}, 0.0)


def predict(row, scorer, reward_model, penalty, sources=None):
    """Mask sources before scoring; a supplied reward table may be shared or subset-fit."""
    sources = reward_model["sources"] if sources is None else sources
    return decode(expected_values(candidate_scores(row, scorer, sources), reward_model), penalty)


def tune_penalty(rows, scorer, reward_model, labels, sources=None, penalties=PENALTIES):
    """Select penalty on calibration Q only, then exact F1, then higher penalty."""
    sources = reward_model["sources"] if sources is None else sources
    calibration = [row for row in rows if row["split"] == "calibration"]
    if not calibration or not penalties:
        raise ValueError("Expected calibration documents and a nonempty penalty grid")
    expectations = [expected_values(candidate_scores(row, scorer, sources), reward_model)
                    for row in calibration]
    trials = []
    for penalty in penalties:
        predictions = [decode(expected, penalty) for expected in expectations]
        metrics = econ04.evaluate(calibration, predictions, labels)
        trials.append({"penalty": penalty, "Q": metrics["Q"],
                       "exact": metrics["exact"], "empty_fp": metrics["empty_fp"]})
    best = max(trials, key=lambda trial: (trial["Q"], trial["exact"]["f1"], trial["penalty"]))
    return best["penalty"], trials


def evaluate(rows, scorer, reward_model, penalty, labels, split="dev", sources=None):
    selected = [row for row in rows if row["split"] == split]
    predictions = [predict(row, scorer, reward_model, penalty, sources) for row in selected]
    return econ04.evaluate(selected, predictions, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Reuse frozen reward bins, scorer and penalty on final")
    args = parser.parse_args()
    if args.final and not REPORT.exists():
        raise FileNotFoundError("--final requires frozen 08.json")
    rows = econ03.load_cache()
    cache_sha = econ03.file_sha256(econ03.CACHE)
    if args.final:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        if report["cache_sha256"] != cache_sha:
            raise ValueError("Frozen candidate cache has changed")
    else:
        frozen = json.loads(SCORER.read_text(encoding="utf-8"))
        if frozen["cache_sha256"] != cache_sha:
            raise ValueError("ECON-04 scorer refers to a different candidate cache")
        scorer, labels = frozen["model"], frozen["official51"]
        reward_model = fit_reward_model(rows, scorer)
        penalty, trials = tune_penalty(rows, scorer, reward_model, labels)
        report = {"experiment": "ECON-08", "inputs": ["cache.jsonl", "04.json"],
                  "cache_sha256": cache_sha, "scorer_sha256": econ03.file_sha256(SCORER),
                  "sources": econ03.SOURCES, "official51": labels, "scorer": scorer,
                  "reward_model": reward_model, "penalty": penalty,
                  "calibration_trials": trials,
                  "selection": "Calibration Q; ties exact micro-F1, then higher FP penalty",
                  "decoder": "Weighted interval scheduling: expected IoU minus FP penalty times risk",
                  "limitation": "Bin rewards use independent best-gold overlaps; selected-set Q uses official one-to-one matching",
                  "final": {"status": "withheld; requires explicit --final"}}
    split = "final" if args.final else "dev"
    report[split] = evaluate(rows, report["scorer"], report["reward_model"], report["penalty"],
                             report["official51"], split)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
