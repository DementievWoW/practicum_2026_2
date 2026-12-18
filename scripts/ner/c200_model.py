"""Streaming CPU verifier for natural, rule-free E8 + LexTCN proposals.

Only ``fit`` consumes caller-supplied rows; no corpus or label inventory is read.
Pass fit-split rows only. Targets are exact (start, end, type) matches, with no
gold injection, synthetic negatives, resampling, or class reweighting. All types
proposed by either source are supported, not just E8's 15 classes.

Scores are soft correctness estimates, not calibrated probabilities or output
decisions. Calibrate selection separately on held-out data. An empty fit returns
an unfitted verifier whose scores are neutral (0.5). Persist the returned model
with ``joblib.dump(model, path)`` and restore with ``joblib.load(path)``.
Memory is bounded by the current document, a fixed candidate batch, and fixed
hash/SGD arrays, rather than the number of training documents or vocabulary.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from dataclasses import dataclass

import pii_rules

Span = tuple[int, int, str]
FeatureMap = dict[Span, dict[str, float]]
HASH_SIZE = 1 << 18
BATCH_SIZE = 256
_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _features(text: str, span: Span, e8: bool, sparse: bool) -> dict[str, float]:
    a, b, kind = span
    # Bound lexical work even for very long proposed spans.
    middle = text[a : min(b, a + 64)]
    tail = text[max(a, b - 64) : b]
    left = text[max(0, a - 64) : a]
    right = text[b : b + 64]
    length = b - a
    local = middle + tail if length > 64 else middle
    f = {
        "bias": 1.0,
        "e8": float(e8),
        "sparse": float(sparse),
        "length": math.log1p(length),
        "digits": sum(c.isdigit() for c in local) / max(1, len(local)),
        "upper": sum(c.isupper() for c in local) / max(1, len(local)),
        "spaces": sum(c.isspace() for c in local) / max(1, len(local)),
        "cuts_left": float(a > 0 and text[a - 1].isalnum() and text[a].isalnum()),
        "cuts_right": float(
            b < len(text) and text[b - 1].isalnum() and text[b].isalnum()
        ),
        "line_left": float(not left.strip() or "\n" in left[-2:]),
        "line_right": float(not right.strip() or "\n" in right[:2]),
        "field_left": float(left.rstrip().endswith((":", "="))),
    }
    # Position-specific roles distinguish field cues, entity tokens and prose.
    for role, value in (
        ("left", left),
        ("right", right),
        ("head", middle),
        ("tail", tail),
    ):
        tokens = _TOKEN.findall(value.casefold())
        tokens = tokens[-4:][::-1] if role in ("left", "tail") else tokens[:4]
        for i, token in enumerate(tokens):
            f[f"{role}:{i}:{token}"] = 1.0
    folded = middle.casefold()
    for size in (2, 3, 4):
        if length >= size:
            f[f"prefix:{size}:{folded[:size]}"] = 1.0
            f[f"suffix:{size}:{tail.casefold()[-size:]}"] = 1.0
    # Preserve shared evidence as well as type-specific role/context effects.
    f.update({f"type:{kind}|{key}": value for key, value in list(f.items())})
    return f


def candidates(text: str, engine, sparse: bool = True) -> tuple[set[Span], FeatureMap]:
    """Scan/select rules once, then featurize non-overlapping model proposals.

    ``engine`` is a rush_engine.Engine; its lazy predictors must be callables
    returning typed span iterables. In particular an independent sparse callable
    can be installed as ``engine._sparse``. Neither B7 nor engine.candidates is used.
    """
    rules = {(c.start, c.end, c.type) for c in pii_rules.select(pii_rules.scan(text))}
    if not text.strip():
        return rules, {}
    e8_spans = set(engine._e8(text))
    sparse_spans = set(engine._sparse(text)) if sparse else set()
    # Prefix maxima also handle nested/overlapping fixed rules in O(log R).
    intervals = sorted((a, b) for a, b, _ in rules)
    starts = [a for a, _ in intervals]
    ends = []
    for _, b in intervals:
        ends.append(max(b, ends[-1] if ends else b))
    result = {}
    for span in sorted(e8_spans | sparse_spans):
        a, b, _ = span
        if not 0 <= a < b <= len(text):
            continue
        i = bisect_left(starts, b) - 1
        if i >= 0 and ends[i] > a:
            continue
        result[span] = _features(text, span, span in e8_spans, span in sparse_spans)
    return rules, result


@dataclass
class Verifier:
    """Joblib-serializable fixed-memory hashing and online logistic head."""

    hasher: object
    classifier: object
    fitted: bool = False


def fit(rows, engine) -> tuple[Verifier, dict[str, int]]:
    """Make one deterministic streaming pass over fit rows, using natural adds.

    With fixed input order and predictors the batching and SGD seed are fixed.
    All candidates count, including single-class batches and sparse-only types.
    No evaluation, threshold tuning or filesystem access is performed here.
    """
    import numpy as np
    from sklearn.feature_extraction import FeatureHasher
    from sklearn.linear_model import SGDClassifier

    model = Verifier(
        FeatureHasher(
            n_features=HASH_SIZE,
            input_type="dict",
            alternate_sign=True,
            dtype=np.float64,
        ),
        SGDClassifier(
            loss="log_loss",
            random_state=200,
            shuffle=False,
            learning_rate="constant",
            eta0=0.01,
            alpha=1e-5,
        ),
    )
    stats = {
        "natural_positives": 0,
        "total_candidates": 0,
        "docs_with_candidates": 0,
        "docs_visited": 0,
    }
    batch, targets = [], []

    def update():
        model.classifier.partial_fit(
            model.hasher.transform(batch), targets, classes=np.array([0, 1])
        )
        model.fitted = True
        batch.clear()
        targets.clear()

    for row in rows:
        stats["docs_visited"] += 1
        _, proposed = candidates(row["text"], engine)
        if not proposed:
            continue
        stats["docs_with_candidates"] += 1
        gold = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
        for span, feature in proposed.items():
            if feature["e8"]:
                feature["sparse"] = feature[f"type:{span[2]}|sparse"] = 0.0
            target = int(span in gold)
            stats["natural_positives"] += target
            stats["total_candidates"] += 1
            batch.append(feature)
            targets.append(target)
            if len(batch) == BATCH_SIZE:
                update()
    if batch:
        update()
    return model, stats


def scores(model: Verifier, features: FeatureMap) -> dict[Span, float]:
    """Return soft positive estimates in bounded batches; accept an empty map."""
    result = {}
    batch = []
    for span in features:
        batch.append(span)
        if len(batch) == BATCH_SIZE:
            _score_batch(model, features, batch, result)
            batch.clear()
    if batch:
        _score_batch(model, features, batch, result)
    return result


def _score_batch(model, features, spans, result):
    if not model.fitted:
        result.update((span, 0.5) for span in spans)
        return
    matrix = model.hasher.transform(features[span] for span in spans)
    probabilities = model.classifier.predict_proba(matrix)[:, 1]
    result.update(
        (span, float(p)) for span, p in zip(spans, probabilities, strict=True)
    )
