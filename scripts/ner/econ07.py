"""ECON-07: hierarchical group times conditional-type logistic probabilities."""

import argparse
import json

import econ03
import econ04
import econ05

REPORT = econ03.OUT / "07.json"
# Fixed ontology, independent of corpus membership, targets, or evaluation scores.
GROUPS = {
    "person": "ИМЯ ФАМИЛИЯ ОТЧЕСТВО ДАТА_РОЖДЕНИЯ МЕСТО_РОЖДЕНИЯ ДОЛЖНОСТЬ",
    "contact": "EMAIL ТЕЛЕФОН URL IP MAC",
    "location": "СТРАНА ГОРОД УЛИЦА ДОМ_КВАРТИРА ИНДЕКС ГЕОЛОКАЦИЯ МЕСТОПОЛОЖЕНИЕ",
    "finance": "БАНК БИК IBAN SWIFT КОРР_СЧЕТ РАСЧЕТНЫЙ_СЧЕТ СЧЕТ ЗАРПЛАТА КАРТА_PAN КАРТА_PIN КАРТА_CVV КАРТА_СРОК",
    "document": "ПАСПОРТ_СЕРИЯ ПАСПОРТ_НОМЕР ПАСПОРТ_КЕМ_ВЫДАН ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ ВУ_СЕРИЯ ВУ_НОМЕР СНИЛС ИНН_ФЛ ИНН_ЮЛ ОГРН ПТС ОСАГО VIN ГОСНОМЕР",
}


def type_group(label):
    if label == econ05.NONE:
        return econ05.NONE
    return next((group for group, labels in GROUPS.items() if label in labels.split()), "other")


def fit_node(matrix, targets):
    """Fit a binary/multinomial logistic node; singleton nodes are constants."""
    from sklearn.linear_model import LogisticRegression

    classes = sorted(set(targets))
    if len(classes) == 1:
        return {"classes": classes, "constant": True}
    classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=econ03.SEED)
    classifier.fit(matrix, targets)
    if int(classifier.n_iter_.max()) >= classifier.max_iter:
        raise RuntimeError("Hierarchical logistic node did not converge")
    return {"classes": classifier.classes_.tolist(), "constant": False,
            "coef": classifier.coef_.tolist(), "intercept": classifier.intercept_.tolist()}


def fit_model(rows, texts, labels):
    """Fit a shared sparse vectorizer, group classifier, and conditional nodes."""
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer

    features, targets = [], []
    for row in rows:
        if row["split"] != "fit":
            continue
        intervals = econ05.interval_features(row, texts[row["id"]], labels)
        features.extend(intervals.values())
        targets.extend(econ05.interval_targets(row, intervals, labels))
    if econ05.NONE not in targets or len(set(targets)) < 2:
        raise ValueError("Fit requires NONE and official typed intervals")
    vectorizer = DictVectorizer(sparse=True, sort=True)
    matrix = vectorizer.fit_transform(features)
    # Сначала интервалы объединяются в фиксированные семантические группы типов.
    groups = [type_group(label) for label in targets]
    conditional = {}
    for group in sorted(set(groups)):
        indices = np.flatnonzero(np.asarray(groups) == group)
        conditional[group] = fit_node(matrix[indices], [targets[i] for i in indices])
    return {"feature_version": econ05.FEATURE_VERSION, "official51": list(labels),
            "vocabulary": vectorizer.vocabulary_, "feature_names": vectorizer.feature_names_,
            "classes": sorted(set(targets)),
            "type_groups": {label: type_group(label) for label in [econ05.NONE, *labels]},
            "group_model": fit_node(matrix, groups), "conditional_models": conditional,
            "fit_intervals": len(targets),
            "settings": {"C": 1.0, "solver": "lbfgs", "max_iter": 2000,
                         "class_weight": None, "singleton_nodes": "constant probability one"}}


def load_pipeline(model):
    """Restore only the frozen transform and numeric node weights."""
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer

    if model["feature_version"] != econ05.FEATURE_VERSION:
        raise ValueError("Unsupported frozen feature version")
    vectorizer = DictVectorizer(sparse=True, sort=True)
    vectorizer.vocabulary_ = model["vocabulary"]
    vectorizer.feature_names_ = model["feature_names"]
    def restore(node):
        return {**node, **({"coef": np.asarray(node["coef"]),
                           "intercept": np.asarray(node["intercept"])} if not node["constant"] else {})}
    return (vectorizer, restore(model["group_model"]),
            {group: restore(node) for group, node in model["conditional_models"].items()})


def node_probabilities(matrix, node):
    import numpy as np
    from scipy.special import expit, softmax

    if node["constant"]:
        return np.ones((matrix.shape[0], 1))
    logits = matrix @ node["coef"].T + node["intercept"]
    if len(node["classes"]) == 2:
        positive = expit(logits[:, 0])
        return np.column_stack((1 - positive, positive))
    return softmax(logits, axis=1)


def score_batch(rows, texts, model, pipeline=None):
    """Batched normalized type probabilities P(group)*P(type|group), including NONE."""
    import numpy as np

    features, intervals = [], []
    for row in rows:
        items = econ05.interval_features(row, texts[row["id"]], model["official51"])
        features.extend(items.values())
        intervals.append(list(items))
    if not features:
        return [{} for _ in rows]
    vectorizer, group_node, conditional = pipeline if pipeline is not None else load_pipeline(model)
    matrix = vectorizer.transform(features)
    group_probs = node_probabilities(matrix, group_node)
    probabilities = np.zeros((len(features), len(model["classes"])))
    columns = {label: i for i, label in enumerate(model["classes"])}
    for i, group in enumerate(group_node["classes"]):
        node = conditional[group]
        # Итоговая вероятность типа равна вероятности группы, умноженной на условную.
        within = node_probabilities(matrix, node)
        for j, label in enumerate(node["classes"]):
            probabilities[:, columns[label]] = group_probs[:, i] * within[:, j]
    result, start = [], 0
    for spans in intervals:
        stop = start + len(spans)
        result.append({span: dict(zip(model["classes"], values.tolist(), strict=True))
                       for span, values in zip(spans, probabilities[start:stop], strict=True)})
        start = stop
    return result


def predict_batch(rows, texts, model, threshold, pipeline=None):
    return [econ04.nonoverlap(econ05.typed_scores(distribution), threshold)
            for distribution in score_batch(rows, texts, model, pipeline)]


def tune_threshold(rows, texts, model, pipeline=None):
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


def evaluate(rows, texts, model, threshold, split="dev", pipeline=None):
    selected = [row for row in rows if row["split"] == split]
    predictions = predict_batch(selected, texts, model, threshold, pipeline)
    return econ04.evaluate(selected, predictions, model["official51"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Reuse frozen hierarchy and threshold on final")
    args = parser.parse_args()
    if args.final and not REPORT.exists():
        raise FileNotFoundError("--final requires frozen 07.json")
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
        report = {"experiment": "ECON-07", "inputs": ["cache.jsonl", "hard-c4/pairs.jsonl"],
                  "cache_sha256": cache_sha, "text_sha256": text_sha, "seed": econ03.SEED,
                  "sources": econ03.SOURCES, "model": model, "threshold": threshold,
                  "calibration_trials": trials,
                  "probabilities": "P(type)=P(group)*P(type|group); NONE is a singleton group",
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
