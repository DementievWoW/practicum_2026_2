"""ECON-05: reusable sparse multinomial interval arbitration on frozen C4 candidates."""

import argparse
import hashlib
import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

import econ03
import econ04

REPORT = econ03.OUT / "05.json"
TEXT_PATH = econ03.BASE / "hard-c4" / "pairs.jsonl"
NONE = "NONE"
FEATURE_VERSION = 1
WORD = re.compile(r"\w+", re.UNICODE)


def load_texts(rows, path=TEXT_PATH):
    """Join only the complete C4 pairs file by ID; IDs never enter features."""
    expected = {row["id"] for row in rows}
    texts = {}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            identity = row["id"]
            if identity not in expected or identity in texts:
                raise ValueError("C4 text IDs do not match the frozen cache")
            texts[identity] = row["text"]
    if len(texts) != 10000 or set(texts) != expected:
        raise ValueError("Expected all 10000 C4 documents, without partial data")
    return texts, digest.hexdigest()


def shape(text):
    """Collapsed Unicode character classes, not candidate identity."""
    result = []
    for char in text:
        kind = "D" if char.isdigit() else "U" if char.isupper() else "L" if char.isalpha() else "S" if char.isspace() else "P"
        if not result or result[-1] != kind:
            result.append(kind)
    return "".join(result[:32])


def interval_features(row, text, labels):
    """One feature dict per unique (a,b), using predictions and text only."""
    labels = set(labels)
    intervals = defaultdict(lambda: defaultdict(set))
    for source in econ03.SOURCES:
        for a, b, label in row["predictions"][source]:
            if label in labels:
                if not 0 <= a < b <= len(text):
                    raise ValueError("Candidate offsets outside the matched document")
                intervals[a, b][source].add(label)
    words = [(match.start(), match.end(), match.group().casefold()) for match in WORD.finditer(text)]
    starts = [a for a, _, _ in words]
    ends = [b for _, b, _ in words]
    result = {}
    for (a, b), support in sorted(intervals.items()):
        value = text[a:b]
        feats = {"length": b - a, "log_length": math.log1p(b - a),
                 "shape": shape(value), "digit_fraction": sum(c.isdigit() for c in value) / len(value),
                 "alpha_fraction": sum(c.isalpha() for c in value) / len(value),
                 "space_fraction": sum(c.isspace() for c in value) / len(value),
                 "source_fraction": len(support) / len(econ03.SOURCES)}
        votes = Counter()
        for source in econ03.SOURCES:
            feats[f"source:{source}"] = int(source in support)
            for label in sorted(support.get(source, ())):
                feats[f"source_type:{source}:{label}"] = 1
                votes[label] += 1
        for label, count in sorted(votes.items()):
            feats[f"type_votes:{label}"] = count / len(econ03.SOURCES)
        left, right = bisect_right(ends, a), bisect_left(starts, b)
        for offset in range(2):
            feats[f"left_word_{offset + 1}"] = words[left - offset - 1][2] if left > offset else "<BOS>"
            feats[f"right_word_{offset + 1}"] = words[right + offset][2] if right + offset < len(words) else "<EOS>"
        result[a, b] = feats
    return result


def interval_targets(row, intervals, labels):
    """Gold is used solely as a fit target, never as an input feature."""
    gold = defaultdict(set)
    for a, b, label in row["gold"]:
        if label in labels:
            gold[a, b].add(label)
    if any(len(types) > 1 for types in gold.values()):
        raise ValueError("Multiclass targets require one official type per gold interval")
    # Метка NONE обучает модель отвергать кандидатные интервалы без совпадения с эталоном.
    return [next(iter(gold[span])) if gold[span] else NONE for span in intervals]


def fit_model(rows, texts, labels):
    """Fit DictVectorizer and multinomial logit only on fit-family intervals."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    features, targets = [], []
    for row in rows:
        if row["split"] != "fit":
            continue
        intervals = interval_features(row, texts[row["id"]], labels)
        features.extend(intervals.values())
        targets.extend(interval_targets(row, intervals, labels))
    if NONE not in targets or len(set(targets)) < 3:
        raise ValueError("Expected NONE and at least two observed official fit types")
    vectorizer = DictVectorizer(sparse=True, sort=True)
    matrix = vectorizer.fit_transform(features)
    # lbfgs uses multinomial loss for three or more classes, without one-vs-rest.
    classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=econ03.SEED)
    classifier.fit(matrix, targets)
    if int(classifier.n_iter_.max()) >= classifier.max_iter:
        raise RuntimeError("Multinomial logit did not converge; model not frozen")
    return {"feature_version": FEATURE_VERSION, "official51": list(labels),
            "vocabulary": vectorizer.vocabulary_, "feature_names": vectorizer.feature_names_,
            "classes": classifier.classes_.tolist(), "coef": classifier.coef_.tolist(),
            "intercept": classifier.intercept_.tolist(), "fit_intervals": len(targets),
            "fit_class_counts": dict(sorted(Counter(targets).items())),
            "settings": {"C": 1.0, "solver": "lbfgs", "max_iter": 2000,
                         "loss": "multinomial", "class_weight": None}}


def load_pipeline(model):
    """Restore a sparse transform and numeric weights from JSON, without refitting."""
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer

    if model["feature_version"] != FEATURE_VERSION:
        raise ValueError("Unsupported frozen feature version")
    vectorizer = DictVectorizer(sparse=True, sort=True)
    vectorizer.vocabulary_ = model["vocabulary"]
    vectorizer.feature_names_ = model["feature_names"]
    return vectorizer, np.asarray(model["coef"]), np.asarray(model["intercept"])


def score_intervals(row, text, model, pipeline=None):
    """Return every class probability per interval, including NONE, for reuse."""
    import numpy as np

    intervals = interval_features(row, text, model["official51"])
    if not intervals:
        return {}
    vectorizer, coefficients, intercept = pipeline if pipeline is not None else load_pipeline(model)
    logits = vectorizer.transform(list(intervals.values())) @ coefficients.T + intercept
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return {span: dict(zip(model["classes"], values.tolist(), strict=True))
            for span, values in zip(intervals, probabilities, strict=True)}


def typed_scores(probabilities):
    """Choose one argmax type per interval; NONE wins ties and emits nothing."""
    result = {}
    for (a, b), distribution in probabilities.items():
        # Сначала выбирается один тип для интервала; смена типа не создаёт второй кандидат.
        label = min(distribution, key=lambda kind: (-distribution[kind], kind != NONE, kind))
        if label != NONE:
            result[a, b, label] = distribution[label]
    return result


def predict(row, text, model, threshold, pipeline=None):
    return econ04.nonoverlap(typed_scores(score_intervals(row, text, model, pipeline)), threshold)


def tune_threshold(rows, texts, model, pipeline=None):
    """Select calibration-only exact micro-F1 using ECON-04's metrics/decoder."""
    pipeline = pipeline if pipeline is not None else load_pipeline(model)
    calibration = [row for row in rows if row["split"] == "calibration"]
    if not calibration:
        raise ValueError("Missing calibration documents")
    scores = [typed_scores(score_intervals(row, texts[row["id"]], model, pipeline)) for row in calibration]
    trials = []
    for i in range(101):
        threshold = i / 100
        predictions = [econ04.nonoverlap(score, threshold) for score in scores]
        trials.append({"threshold": threshold,
                       **econ04.exact_metrics(calibration, predictions, model["official51"])})
    best = max(trials, key=lambda trial: (trial["f1"], trial["threshold"]))
    return best["threshold"], trials


def evaluate(rows, texts, model, threshold, split="dev", pipeline=None):
    pipeline = pipeline if pipeline is not None else load_pipeline(model)
    selected = [row for row in rows if row["split"] == split]
    predictions = [predict(row, texts[row["id"]], model, threshold, pipeline) for row in selected]
    return econ04.evaluate(selected, predictions, model["official51"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Reuse frozen vectorizer, model, and threshold on final")
    args = parser.parse_args()
    if args.final and not REPORT.exists():
        raise FileNotFoundError("--final requires frozen 05.json")
    rows = econ03.load_cache()
    texts, text_sha = load_texts(rows)
    cache_sha = econ03.file_sha256(econ03.CACHE)
    if args.final:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        if report["cache_sha256"] != cache_sha or report["text_sha256"] != text_sha:
            raise ValueError("Frozen candidate cache or C4 text input has changed")
    else:
        from lex51_run import read_classes

        model = fit_model(rows, texts, list(read_classes()))
        threshold, trials = tune_threshold(rows, texts, model)
        report = {"experiment": "ECON-05", "inputs": ["cache.jsonl", "hard-c4/pairs.jsonl"],
                  "cache_sha256": cache_sha, "text_sha256": text_sha, "seed": econ03.SEED,
                  "sources": econ03.SOURCES, "model": model, "threshold": threshold,
                  "calibration_trials": trials,
                  "selection": "Calibration exact micro-F1; grid 0..1 step .01; ties higher threshold",
                  "decoder": "Interval argmax including NONE, then ECON-04 nonoverlap on p-threshold",
                  "features": "Source/type votes, interval length, character shape, two nearby words per side; no IDs, families, domains, pairs, or gold features",
                  "final": {"status": "withheld; requires explicit --final"}}
    split = "final" if args.final else "dev"
    report[split] = evaluate(rows, texts, report["model"], report["threshold"], split)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
