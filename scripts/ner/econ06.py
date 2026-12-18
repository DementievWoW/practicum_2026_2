"""ECON-06: batched CPU CatBoost on ECON-05 interval features."""

import argparse
import json
import tempfile
from pathlib import Path

import econ03
import econ04
import econ05

REPORT = econ03.OUT / "06.json"
TOP_FEATURES = 256
PARAMS = {"loss_function": "MultiClass", "task_type": "CPU", "thread_count": 4,
          "depth": 4, "iterations": 70, "random_seed": econ03.SEED,
          "learning_rate": 0.1, "verbose": False, "allow_writing_files": False}


def interval_batch(rows, texts, labels):
    """Flatten ECON-05 features while retaining each document's interval order."""
    features, intervals = [], []
    for row in rows:
        items = econ05.interval_features(row, texts[row["id"]], labels)
        intervals.append(list(items))
        features.extend(items.values())
    return features, intervals


def fit_model(rows, texts, labels):
    """Select frequent sparse columns and train CatBoost exclusively on fit."""
    import numpy as np
    from catboost import CatBoostClassifier
    from sklearn.feature_extraction import DictVectorizer

    fit = [row for row in rows if row["split"] == "fit"]
    features, intervals = interval_batch(fit, texts, labels)
    targets = [target for row, spans in zip(fit, intervals, strict=True)
               for target in econ05.interval_targets(row, spans, labels)]
    if econ05.NONE not in targets or len(set(targets)) < 3:
        raise ValueError("Expected NONE and at least two official fit types")
    vectorizer = DictVectorizer(sparse=True, sort=True)
    matrix = vectorizer.fit_transform(features)
    names = vectorizer.get_feature_names_out().tolist()
    # Отбор ограничивает разреженную матрицу 256 признаками по частоте на fit-кандидатах.
    frequencies = np.asarray(matrix.getnnz(axis=0)).ravel()
    columns = sorted(range(len(names)), key=lambda i: (-int(frequencies[i]), names[i]))[:TOP_FEATURES]
    selected_names = [names[i] for i in columns]
    classifier = CatBoostClassifier(**PARAMS)
    # Обучение и пакетный predict_proba используют матрицу только выбранных признаков.
    classifier.fit(matrix[:, columns].astype(np.float32), targets)
    with tempfile.TemporaryDirectory(prefix="econ06-", dir="/tmp/kilo") as directory:
        path = Path(directory) / "model.json"
        classifier.save_model(str(path), format="json")
        artifact = json.loads(path.read_text(encoding="utf-8"))
    return {"feature_version": econ05.FEATURE_VERSION, "official51": list(labels),
            "feature_names": selected_names,
            "vocabulary": {name: i for i, name in enumerate(selected_names)},
            "selection": "Top 256 fit candidate nonzero frequencies; lexical ties",
            "feature_frequencies": {names[i]: int(frequencies[i]) for i in columns},
            "original_feature_count": len(names), "classes": classifier.classes_.tolist(),
            "fit_intervals": len(targets), "params": PARAMS, "catboost_model": artifact}


def load_pipeline(model):
    """Restore the selected sparse transform and frozen embedded CatBoost model."""
    from catboost import CatBoostClassifier
    from sklearn.feature_extraction import DictVectorizer

    if model["feature_version"] != econ05.FEATURE_VERSION:
        raise ValueError("Unsupported frozen feature version")
    vectorizer = DictVectorizer(sparse=True, sort=True)
    vectorizer.vocabulary_ = model["vocabulary"]
    vectorizer.feature_names_ = model["feature_names"]
    classifier = CatBoostClassifier(thread_count=4)
    with tempfile.TemporaryDirectory(prefix="econ06-", dir="/tmp/kilo") as directory:
        path = Path(directory) / "model.json"
        path.write_text(json.dumps(model["catboost_model"]), encoding="utf-8")
        classifier.load_model(str(path), format="json")
    if classifier.classes_.tolist() != model["classes"]:
        raise ValueError("Frozen CatBoost class order mismatch")
    return vectorizer, classifier


def score_batch(rows, texts, model, pipeline=None):
    """One predict_proba call for all supplied documents; preserve empty docs."""
    import numpy as np

    features, intervals = interval_batch(rows, texts, model["official51"])
    if not features:
        return [{} for _ in rows]
    vectorizer, classifier = pipeline if pipeline is not None else load_pipeline(model)
    matrix = vectorizer.transform(features).astype(np.float32)
    probabilities = classifier.predict_proba(matrix, thread_count=4)
    result, start = [], 0
    for spans in intervals:
        stop = start + len(spans)
        result.append({span: dict(zip(model["classes"], values.tolist(), strict=True))
                       for span, values in zip(spans, probabilities[start:stop], strict=True)})
        start = stop
    return result


def tune_threshold(rows, texts, model, pipeline=None):
    """Calibration-only exact micro-F1 with ECON-05 NONE gating/ECON-04 decoding."""
    calibration = [row for row in rows if row["split"] == "calibration"]
    if not calibration:
        raise ValueError("Missing calibration documents")
    scores = [econ05.typed_scores(distribution)
              for distribution in score_batch(calibration, texts, model, pipeline)]
    trials = []
    for i in range(101):
        threshold = i / 100
        predictions = [econ04.nonoverlap(score, threshold) for score in scores]
        trials.append({"threshold": threshold,
                       **econ04.exact_metrics(calibration, predictions, model["official51"])})
    best = max(trials, key=lambda trial: (trial["f1"], trial["threshold"]))
    return best["threshold"], trials


def predict_batch(rows, texts, model, threshold, pipeline=None):
    return [econ04.nonoverlap(econ05.typed_scores(distribution), threshold)
            for distribution in score_batch(rows, texts, model, pipeline)]


def evaluate(rows, texts, model, threshold, split="dev", pipeline=None):
    selected = [row for row in rows if row["split"] == split]
    predictions = predict_batch(selected, texts, model, threshold, pipeline)
    return econ04.evaluate(selected, predictions, model["official51"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Reuse frozen CatBoost, features, and threshold on final")
    args = parser.parse_args()
    if args.final and not REPORT.exists():
        raise FileNotFoundError("--final requires frozen 06.json")
    rows = econ03.load_cache()
    texts, text_sha = econ05.load_texts(rows)
    cache_sha = econ03.file_sha256(econ03.CACHE)
    if args.final:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        if report["cache_sha256"] != cache_sha or report["text_sha256"] != text_sha:
            raise ValueError("Frozen candidate cache or C4 text input has changed")
        pipeline = load_pipeline(report["model"])
    else:
        from lex51_run import read_classes

        model = fit_model(rows, texts, list(read_classes()))
        pipeline = load_pipeline(model)
        threshold, trials = tune_threshold(rows, texts, model, pipeline)
        report = {"experiment": "ECON-06", "inputs": ["cache.jsonl", "hard-c4/pairs.jsonl"],
                  "cache_sha256": cache_sha, "text_sha256": text_sha, "seed": econ03.SEED,
                  "sources": econ03.SOURCES, "model": model, "threshold": threshold,
                  "calibration_trials": trials,
                  "selection": "Calibration exact micro-F1; grid 0..1 step .01; ties higher threshold",
                  "decoder": "ECON-05 interval argmax including NONE; ECON-04 nonoverlap",
                  "final": {"status": "withheld; requires explicit --final"}}
    split = "final" if args.final else "dev"
    report[split] = evaluate(rows, texts, report["model"], report["threshold"], split, pipeline)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
