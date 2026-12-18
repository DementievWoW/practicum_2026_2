"""CPU sparse candidate retyper/refiner. No experiment runs on import.

API: Foundation(crf_dir), fit(rows, foundation), calibrate(engine, rows),
engine.predict(text, mode='both'), engine.save(path), load(path).
Only fit() adds gold intervals; prediction and calibration never receive gold.
Artifacts are JSON, including learned sparse coefficients (not a pickle).
"""

import argparse
import ast
import hashlib
import importlib
import json
import math
import re
import statistics
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "experiments/ner/ml_scraber/data"
DEFAULT_OUT = ROOT / "experiments/ner/ml_scraber"
NONE = "NONE"
MODES = ("verify", "retype", "boundary", "both")
FORMAT = 1
FIELD = re.compile(
    r"""(?:["']?[\w ./-]{1,60}["']?\s*[:=]\s*)(?:"([^"\n]+)"|'([^'\n]+)'|([^\n;|,}]+))"""
)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    """Fingerprint the local import closure without importing data builders."""
    directory = Path(__file__).resolve().parent
    pending = ["scraber", "v3_run", "cycle_crf", "lex_run"]
    result = {}
    while pending:
        name = pending.pop()
        path = directory / (name + ".py")
        if name in result or not path.is_file():
            continue
        result[name] = file_hash(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                pending.extend(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                pending.append(node.module.split(".")[0])
    return result


class Foundation:
    def __init__(self, crf_dir):
        import cycle_crf
        import v3_run

        self.crf_dir = Path(crf_dir).resolve()
        self.labels = tuple(cycle_crf._inventory(51))
        metadata = json.loads((self.crf_dir / "metadata-51.json").read_text())
        if set(metadata["labels"]) != set(self.labels):
            raise ValueError("CRF inventory differs from official 51 labels")
        self.crf = cycle_crf.load(self.crf_dir, 51)
        self.pool = v3_run.pool
        self.rules = importlib.import_module("pii_rules")

    def fingerprint(self):
        return {
            name: file_hash(self.crf_dir / name)
            for name in ("metadata-51.json", "model-51.crfsuite")
        }

    def propose(self, text):
        # Do not select or collapse overlapping/type alternatives here.
        result = defaultdict(set)
        for a, b, label in self.pool(text, self.crf):
            if label in self.labels and 0 <= a < b <= len(text):
                result[a, b].add(label)
        # Independent structural proposals are untyped, not always-positive rules.
        for match in FIELD.finditer(text):
            group = next(i for i in (1, 2, 3) if match.group(i) is not None)
            a, b = match.span(group)
            while a < b and text[a].isspace():
                a += 1
            while b > a and text[b - 1].isspace():
                b -= 1
            if a < b:
                result[a, b]  # retain untyped intervals
        return dict(result)

    def raw(self, text):
        return {
            (c.start, c.end, c.type)
            for c in self.rules.select(self.rules.scan(text))
            if c.type in self.labels
        }


def variants(text, interval, radius):
    a, b = interval
    return {
        (a + da, b + db)
        for da in range(-radius, radius + 1)
        for db in range(-radius, radius + 1)
        if 0 <= a + da < b + db <= len(text)
    }


def expand(text, pool, radius):
    result = defaultdict(set)
    for interval, votes in pool.items():
        for alternative in variants(text, interval, radius):
            result[alternative].update(votes)
    return dict(result)


def features(text, interval, pool):
    """Same observable features for natural, injected, and jittered intervals.

    No row IDs, family IDs, supervision, injection flags, or parent provenance.
    Nearby detector votes are recomputed from the unmodified natural pool.
    """
    a, b = interval
    value = text[a:b]
    f = {
        "bias": 1.0,
        "length": math.log1p(b - a),
        "digits": sum(c.isdigit() for c in value) / len(value),
        "alpha": sum(c.isalpha() for c in value) / len(value),
        "spaces": value.count(" ") / len(value),
        "left_edge": text[a - 1 : a] if a else "BOS",
        "right_edge": text[b : b + 1] or "EOS",
        "first": value[0],
        "last": value[-1],
        "leading_space": float(value[0].isspace()),
        "trailing_space": float(value[-1].isspace()),
    }
    for side, chunk in (
        ("left", text[max(0, a - 96) : a]),
        ("right", text[b : b + 64]),
        ("value", value),
    ):
        tokens = re.findall(r"\w+|[^\w\s]", chunk.lower())
        tokens = tokens[-12:] if side == "left" else tokens[:12]
        for token in tokens:
            f[side + ":" + token] = 1.0
        for i in range(len(tokens) - 1):
            f[side + ":" + " ".join(tokens[i : i + 2])] = 1.0
    shape = re.sub(r"[A-ZА-ЯЁ]", "A", value)
    shape = re.sub(r"[a-zа-яё]", "a", shape)
    shape = re.sub(r"\d", "0", shape)
    f["shape:" + shape[:48]] = 1.0
    for size in (1, 2, 3, 4):
        f["prefix:" + value[:size].lower()] = 1.0
        f["suffix:" + value[-size:].lower()] = 1.0
    for (x, y), votes in pool.items():
        overlap = max(0, min(b, y) - max(a, x))
        if not overlap:
            continue
        iou = overlap / (max(b, y) - min(a, x))
        for label in votes:
            f["vote:" + label] = max(f.get("vote:" + label, 0), iou)
            if abs(a - x) <= 3 and abs(b - y) <= 3:
                f[f"offset:{label}:{a - x}:{b - y}"] = 1.0
    return f


def gold_set(row):
    return {(e["start"], e["end"], e["type"]) for e in row["entities"]}


def training_examples(rows, foundation, radius):
    # Только при обучении добавляем пропущенные эталонные границы и их сдвиги.
    x, y = [], []
    counts = {
        k: Counter(
            natural=0,
            injected=0,
            natural_typed_positive=0,
            natural_typed_negative=0,
            jitter_negative=0,
        )
        for k in foundation.labels
    }
    natural_none = 0
    for row in rows:
        text = row["text"]
        pool = foundation.propose(text)
        targets = {}
        for a, b, label in gold_set(row):
            if (a, b) in targets and targets[a, b] != label:
                raise ValueError(
                    "Multitype gold at one interval cannot train a single retyper"
                )
            targets[a, b] = label
            counts[label]["natural" if (a, b) in pool else "injected"] += 1
        natural_none += sum(interval not in targets for interval in pool)
        for interval, votes in pool.items():
            for label in votes:
                outcome = (
                    "natural_typed_positive"
                    if targets.get(interval) == label
                    else "natural_typed_negative"
                )
                counts[label][outcome] += 1
        intervals = set(expand(text, pool, radius)) | set(targets)
        # Missing gold is added ONLY here; perturbations teach exact boundaries.
        # Jitter радиусом задаёт предел обучаемой точности границ.
        for interval, label in targets.items():
            jitter = variants(text, interval, radius)
            intervals.update(jitter)
            counts[label]["jitter_negative"] += sum(k not in targets for k in jitter)
        for interval in sorted(intervals):
            x.append(features(text, interval, pool))
            y.append(targets.get(interval, NONE))
    observed = set(y) - {NONE}
    if observed != set(foundation.labels) or len(observed) != 51:
        raise ValueError(
            f"Fit must cover all 51 labels; missing {set(foundation.labels) - observed}"
        )
    if NONE not in y:
        raise ValueError("Fit has no negative candidate intervals")
    return (
        x,
        y,
        {
            "by_class": counts,
            "natural_none": natural_none,
            "training_none": y.count(NONE),
            "examples": len(y),
        },
    )


def fit(rows, foundation, radius=2, seed=17):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    x, y, log = training_examples(rows, foundation, radius)
    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform(x)
    classifier = LogisticRegression(
        solver="lbfgs", max_iter=400, random_state=seed, C=1.0
    ).fit(matrix, y)
    log["iterations"] = classifier.n_iter_.tolist()
    log["converged"] = bool(max(classifier.n_iter_) < classifier.max_iter)
    log["feature_count"] = matrix.shape[1]
    model = {
        "classes": classifier.classes_.tolist(),
        "vocabulary": vectorizer.vocabulary_,
        "coef": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
    }
    return Engine(foundation, model, radius), log


def wis(scores, threshold):
    ordered = sorted(
        (b, a, label, p - threshold)
        for (a, b, label), p in scores.items()
        if p > threshold
    )
    ends, links, best = [], [], [0.0]
    for b, a, label, weight in ordered:
        prev = bisect_right(ends, a)
        take = best[prev] + weight > best[-1]
        links.append(prev if take else None)
        best.append(best[prev] + weight if take else best[-1])
        ends.append(b)
    result, i = set(), len(ordered)
    while i:
        prev = links[i - 1]
        if prev is None:
            i -= 1
        else:
            b, a, label, _ = ordered[i - 1]
            result.add((a, b, label))
            i = prev
    return result


class Engine:
    def __init__(self, foundation, model, radius=2, thresholds=None, metadata=None):
        import numpy as np
        from scipy.sparse import csr_matrix

        self.foundation, self.model, self.radius = foundation, model, radius
        self.thresholds = thresholds or {}
        self.metadata = metadata or {}
        self.weights = np.asarray(model["coef"], dtype="float64")
        self.intercept = np.asarray(model["intercept"], dtype="float64")
        self.csr = csr_matrix

    def probabilities(self, text, intervals, pool):
        import numpy as np

        vocabulary = self.model["vocabulary"]
        values, columns, pointers = [], [], [0]
        for interval in intervals:
            for key, value in features(text, interval, pool).items():
                if isinstance(value, str):
                    key, value = key + "=" + value, 1.0
                if key in vocabulary:
                    columns.append(vocabulary[key])
                    values.append(value)
            pointers.append(len(values))
        matrix = self.csr(
            (values, columns, pointers), shape=(len(intervals), len(vocabulary))
        )
        logits = matrix @ self.weights.T + self.intercept
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return probabilities

    def score_modes(self, text):
        pool = self.foundation.propose(text)
        expanded = expand(text, pool, self.radius)
        intervals = sorted(expanded)
        result = {mode: {} for mode in MODES}
        if not intervals:
            return result
        probabilities = self.probabilities(text, intervals, pool)
        for interval, probs in zip(intervals, probabilities):
            # Identical intervals conflict in WIS, so only their best allowed label matters.
            ranked = sorted(
                (
                    (float(p), label)
                    for label, p in zip(self.model["classes"], probs)
                    if label != NONE
                ),
                key=lambda x: (-x[0], x[1]),
            )
            for mode, allowed in [
                ("both", None),
                ("boundary", expanded[interval]),
                ("retype", None),
                ("verify", pool.get(interval, set())),
            ]:
                if mode in ("retype", "verify") and interval not in pool:
                    continue
                for p, label in ranked:
                    if allowed is None or label in allowed:
                        result[mode][(*interval, label)] = p
                        break
        return result

    def predict(self, text, mode="both"):
        if mode == "raw":
            return self.foundation.raw(text)
        if mode not in MODES or mode not in self.thresholds:
            raise ValueError("Unknown mode or uncalibrated engine")
        return wis(self.score_modes(text)[mode], self.thresholds[mode])

    def save(self, path):
        if set(self.thresholds) != set(MODES):
            raise ValueError("Calibrate all modes before freezing")
        artifact = {
            "format": FORMAT,
            "model": self.model,
            "radius": self.radius,
            "thresholds": self.thresholds,
            "metadata": self.metadata,
            "labels": list(self.foundation.labels),
            "crf_dir": str(self.foundation.crf_dir),
            "crf_hashes": self.foundation.fingerprint(),
            "source_hashes": source_hashes(),
        }
        artifact["fingerprint"] = digest(artifact)
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite frozen artifact: {path}")
        with path.open("x", encoding="utf-8") as handle:
            json.dump(artifact, handle, sort_keys=True)
        return artifact["fingerprint"]


def load(path):
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    fingerprint = artifact.pop("fingerprint")
    if artifact["format"] != FORMAT or digest(artifact) != fingerprint:
        raise ValueError("Artifact integrity/format mismatch")
    if artifact["source_hashes"] != source_hashes():
        raise ValueError("Foundation/scorer source changed since freeze")
    foundation = Foundation(artifact["crf_dir"])
    if foundation.fingerprint() != artifact["crf_hashes"]:
        raise ValueError("CRF changed since freeze")
    if list(foundation.labels) != artifact["labels"]:
        raise ValueError("Inventory changed since freeze")
    engine = Engine(
        foundation,
        artifact["model"],
        artifact["radius"],
        artifact["thresholds"],
        artifact["metadata"],
    )
    engine.fingerprint = fingerprint
    return engine


def calibrate(engine, rows, empty_fp_limit=0):
    from lex_run import metrics

    scores = [engine.score_modes(row["text"]) for row in rows]
    grids = {}
    for mode in MODES:
        grid = []
        # Границы порога фиксированы сеткой и не гарантируют глобальный оптимум.
        for threshold in (
            0.01,
            0.025,
            0.05,
            0.1,
            0.15,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.7,
            0.8,
            0.9,
            0.95,
            0.99,
            1.0,
        ):
            m = metrics(
                rows,
                [wis(s[mode], threshold) for s in scores],
                engine.foundation.labels,
            )
            grid.append({"threshold": threshold, **m})
        # Калибровка использует отдельный split и лексикографические метрики.
        best = max(
            grid,
            key=lambda m: (
                -max(0, m["empty_fp"] - empty_fp_limit),
                m["q_supported"],
                m["macro"],
                m["micro"],
                -m["empty_fp"],
                m["threshold"],
            ),
        )
        engine.thresholds[mode] = best["threshold"]
        grids[mode] = grid
    return grids


def candidate_recall(rows, pools, labels):
    counts = {label: Counter(gold=0, typed=0, interval=0) for label in labels}
    for row, pool in zip(rows, pools, strict=True):
        for a, b, label in gold_set(row):
            counts[label]["gold"] += 1
            counts[label]["interval"] += (a, b) in pool
            counts[label]["typed"] += label in pool.get((a, b), ())
    return {
        k: {
            **v,
            "interval_recall": v["interval"] / v["gold"] if v["gold"] else None,
            "typed_recall": v["typed"] / v["gold"] if v["gold"] else None,
        }
        for k, v in counts.items()
    }


def evaluate(engine, rows, latency_repeats=3):
    from lex_run import metrics

    labels = engine.foundation.labels
    pools = [engine.foundation.propose(r["text"]) for r in rows]
    after = [expand(r["text"], p, engine.radius) for r, p in zip(rows, pools)]
    # Retyping can assign any trained type to any expanded interval.
    both = [{interval: labels for interval in p} for p in after]
    scores = [engine.score_modes(r["text"]) for r in rows]
    result = {
        mode: metrics(
            rows, [wis(s[mode], engine.thresholds[mode]) for s in scores], labels
        )
        for mode in MODES
    }
    result["raw"] = metrics(
        rows, [engine.predict(r["text"], "raw") for r in rows], labels
    )
    result["candidate_recall"] = {
        "before": candidate_recall(rows, pools, labels),
        "after_retype": candidate_recall(
            rows, [{interval: labels for interval in p} for p in pools], labels
        ),
        "after_boundary": candidate_recall(rows, after, labels),
        "after_both": candidate_recall(rows, both, labels),
    }
    latency = {}
    for mode in ("raw", *MODES):
        for row in rows[: min(3, len(rows))]:
            engine.predict(row["text"], mode)
        times = []
        for _ in range(latency_repeats):
            for row in rows:
                start = time.perf_counter_ns()
                engine.predict(row["text"], mode)
                times.append((time.perf_counter_ns() - start) / 1e6)
        ordered = sorted(times)
        latency[mode] = {
            "n": len(times),
            "median_ms": statistics.median(times),
            "p95_ms": ordered[math.ceil(0.95 * len(times)) - 1],
            "mean_ms": statistics.mean(times),
        }
    result["warm_single_document_cpu_latency"] = latency
    return result


def read_rows(path, labels):
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Empty split: {path}")
    ids = set()
    for row in rows:
        if not isinstance(row["text"], str) or not isinstance(
            row["family_id"], (str, int)
        ):
            raise TypeError("Invalid text/family_id")
        identity = digest(row["id"])
        if identity in ids:
            raise ValueError("Duplicate document ID")
        ids.add(identity)
        for a, b, label in gold_set(row):
            if (
                label not in labels
                or not isinstance(a, int)
                or not isinstance(b, int)
                or not 0 <= a < b <= len(row["text"])
            ):
                raise ValueError("Invalid gold entity")
    return rows


def identities(rows):
    return {
        "ids": sorted({digest(r["id"]) for r in rows}),
        "families": sorted({digest(r["family_id"]) for r in rows}),
        "texts": sorted({digest(r["text"]) for r in rows}),
    }


def disjoint(left, right):
    for key in ("ids", "families", "texts"):
        if set(left[key]) & set(right[key]):
            raise ValueError(f"Split leakage: shared {key}")


def runtime():
    import importlib.metadata
    import os
    import platform

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn", "torch", "python-crfsuite")
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--crf", type=Path, help="Required for fit; existing CPU CRF directory"
    )
    parser.add_argument("--artifact", type=Path)
    parser.add_argument(
        "--final", action="store_true", help="Load frozen artifact; evaluate blind only"
    )
    parser.add_argument("--blind", type=Path, default=DEFAULT_OUT / "blind.jsonl")
    parser.add_argument("--radius", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--empty-fp-limit", type=int, default=0)
    parser.add_argument("--latency-repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.latency_repeats < 1 or args.empty_fp_limit < 0:
        parser.error("repeats must be positive and FP limit nonnegative")
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    artifact = args.artifact or args.out / "scraber.json"
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.final:
            engine = load(artifact)
            blind = read_rows(args.blind, engine.foundation.labels)
            for previous in engine.metadata["split_identities"].values():
                disjoint(previous, identities(blind))
            report = {
                "split": "blind",
                "fingerprint": engine.fingerprint,
                "blind_sha256": file_hash(args.blind),
                "runtime": runtime(),
                "results": evaluate(engine, blind, args.latency_repeats),
            }
            report_path = args.out / "final-report.json"
        else:
            if not args.crf:
                parser.error("--crf is required for fitting")
            if artifact.exists():
                raise FileExistsError(
                    "Frozen artifact exists; choose a fresh --artifact"
                )
            foundation = Foundation(args.crf)
            # Blind is deliberately not opened, hashed, or even checked here.
            splits = {
                name: read_rows(args.data / f"{name}.jsonl", foundation.labels)
                for name in ("fit", "calibration", "dev")
            }
            split_ids = {name: identities(rows) for name, rows in splits.items()}
            for a, b in (
                ("fit", "calibration"),
                ("fit", "dev"),
                ("calibration", "dev"),
            ):
                disjoint(split_ids[a], split_ids[b])
            engine, training = fit(splits["fit"], foundation, args.radius, args.seed)
            print(json.dumps({"training": training}, sort_keys=True), flush=True)
            grid = calibrate(engine, splits["calibration"], args.empty_fp_limit)
            engine.metadata = {
                "split_identities": split_ids,
                "split_sha256": {
                    name: file_hash(args.data / f"{name}.jsonl") for name in splits
                },
                "seed": args.seed,
                "training": training,
                "empty_fp_limit": args.empty_fp_limit,
                "calibration_grid": grid,
                "runtime": runtime(),
            }
            fingerprint = engine.save(artifact)
            # Evaluate the actual frozen/loadable engine, not the fitting object.
            engine = load(artifact)
            report = {
                "split": "dev",
                "fingerprint": fingerprint,
                "training": training,
                "thresholds": engine.thresholds,
                "runtime": runtime(),
                "results": evaluate(engine, splits["dev"], args.latency_repeats),
            }
            report_path = args.out / "dev-report.json"
        with report_path.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=True, sort_keys=True, indent=2)
        print(
            json.dumps(
                {"report": str(report_path), "fingerprint": report["fingerprint"]}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
