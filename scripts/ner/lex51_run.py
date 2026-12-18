"""Local all-class synthetic benchmark of rules, compact CRF and arbitration."""

import argparse
import hashlib
import json
import math
import platform
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import pii_rules
import torch
from corpus import LABELS
from lex_run import Lex, benchmark, metrics, train
from lex_speed import compact
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "experiments/ner/lex51-data"
DEFAULT_OUT = ROOT / "experiments/ner/lex51-results"
SECTIONS = ("train", "arb_train", "dev", "transfer")


def read_classes():
    text = (ROOT / "extracted/docs/classes.md").read_text(encoding="utf-8")
    classes = tuple(re.findall(r"^\|[^|]*\(`([^`]+)`\)", text, re.MULTILINE))
    if len(set(classes)) != 51 or not set(LABELS).issubset(classes):
        raise ValueError("Class inventory mismatch")
    return classes


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


@dataclass
class Evidence:
    rules: dict
    neural: set

    def hybrid(self):
        return self.rules.keys() | {
            key for key in self.neural if not any(overlap(key, r) for r in self.rules)
        }

    def contenders(self):
        # Structural rules retain priority. Uncontested rules are never filtered.
        locked = {key for key in self.rules if key[2] not in LABELS}
        neural = {
            key for key in self.neural if not any(overlap(key, r) for r in locked)
        }
        contested = {
            key
            for key in self.rules
            if key not in locked and any(key != n and overlap(key, n) for n in neural)
        }
        fixed = self.rules.keys() - contested
        return fixed, sorted(contested | {n for n in neural if n not in fixed})

    def features(self, key):
        a, b, label = key
        rule = self.rules.get(key)
        return {
            "class": label,
            "length": min(5, (b - a).bit_length()),
            "rule": rule.rule if rule else "none",
            "anchor": rule.anchor if rule else "none",
            "checksum": rule.checksum if rule else "none",
            "from_crf": float(key in self.neural),
            "conflicts": float(any(r != key and overlap(key, r) for r in self.rules)),
        }


def candidates(text, predict):
    return Evidence(
        {(r.start, r.end, r.type): r for r in pii_rules.select(pii_rules.scan(text))},
        predict(text),
    )


def resolve(fixed, keys, scores, threshold):
    out = set(fixed)
    for key, score in sorted(
        zip(keys, scores, strict=True), key=lambda x: (-x[1], x[0])
    ):
        if score >= threshold and not any(overlap(key, other) for other in out):
            out.add(key)
    return out


def run_seed(args, seed, rows, labels):
    args.seed = seed
    # Other classes are fully annotated but are not outputs of this specialist.
    ctx = [
        {**r, "entities": [e for e in r["entities"] if e["type"] in LABELS]}
        for r in rows["train"]
    ]
    record = train(args, 8, ctx, None)
    model = Lex(8).eval()
    model.load_state_dict(record.pop("weights"))
    torch.save(model.state_dict(), args.out / f"crf-{seed}.pt")
    predict, record["nonzero_rows"] = compact(model)
    x, y = [], []
    for row in rows["arb_train"]:
        ev = candidates(row["text"], predict)
        _, keys = ev.contenders()
        gold = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
        x.extend(ev.features(key) for key in keys)
        y.extend(key in gold for key in keys)
    vec = DictVectorizer()
    clf = LogisticRegression(max_iter=500, random_state=seed).fit(
        vec.fit_transform(x), y
    )
    coef = dict(zip(vec.feature_names_, clf.coef_[0].tolist(), strict=True))
    intercept = float(clf.intercept_[0])
    record["arb_examples"] = {"candidates": len(y), "positive": sum(y)}

    def score(ev):
        fixed, keys = ev.contenders()
        scores = []
        for key in keys:
            z = intercept + sum(
                coef.get(f"{name}={value}", 0.0)
                if isinstance(value, str)
                else value * coef.get(name, 0.0)
                for name, value in ev.features(key).items()
            )
            scores.append(1 / (1 + math.exp(-z)))
        return fixed, keys, scores

    def evaluate(split):
        rs = rows[split]
        evs = [candidates(r["text"], predict) for r in rs]
        scored = [score(ev) for ev in evs]
        result = {
            "rules": metrics(rs, [ev.rules.keys() for ev in evs], labels),
            "compact": metrics(rs, [ev.neural for ev in evs], labels),
            "hybrid": metrics(rs, [ev.hybrid() for ev in evs], labels),
        }
        return rs, result, scored

    rs, dev, scored = evaluate("dev")
    grid = [i / 20 for i in range(1, 21)]
    calibration = {
        t: metrics(rs, [resolve(*item, t) for item in scored], labels) for t in grid
    }
    threshold = max(
        grid,
        key=lambda t: (calibration[t]["q_supported"], -calibration[t]["empty_fp"], t),
    )
    record["threshold"] = threshold
    (args.out / f"arb-{seed}.json").write_text(
        json.dumps(
            {"coef": coef, "intercept": intercept, "threshold": threshold},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    record["grid_q"] = {t: v["q_supported"] for t, v in calibration.items()}
    dev["calibrated"] = calibration[threshold]
    record["scores"] = {"dev": dev}
    for split in ("transfer", "ocr"):
        if split in rows:
            rs, values, scored = evaluate(split)
            values["calibrated"] = metrics(
                rs, [resolve(*item, threshold) for item in scored], labels
            )
            record["scores"][split] = values
    methods = {
        "rules": lambda text: pii_rules.select(pii_rules.scan(text)),
        "compact": predict,
        "hybrid": lambda text: candidates(text, predict).hybrid(),
        "calibrated": lambda text: resolve(
            *score(candidates(text, predict)), threshold
        ),
    }
    measures = {key: [] for key in methods}
    order = list(methods)
    for _ in range(5):
        for key in order:
            measures[key].append(benchmark(methods[key], rows["dev"]))
        order = order[1:] + order[:1]
    record["timing"] = measures
    for method, result in record["scores"]["transfer"].items():
        print(
            seed,
            method,
            round(result["macro"], 4),
            round(result["q_supported"], 4),
            round(statistics.median(t["docs_s"] for t in measures[method])),
            flush=True,
        )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 431])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--ocr", action="store_true", help="Test synthetic OCR-like corruption"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    paths = {s: args.data / f"{s}.jsonl" for s in SECTIONS}
    rows = {
        s: list(map(json.loads, p.read_text(encoding="utf-8").splitlines()))
        for s, p in paths.items()
    }
    labels = read_classes()
    for split in SECTIONS:
        if {e["type"] for r in rows[split] for e in r["entities"]} != set(labels):
            raise ValueError(f"Incomplete class coverage: {split}")
    if args.ocr:
        from lex51_ocr import corrupt

        rows["ocr"] = list(corrupt(rows["transfer"]))
        if len(rows["ocr"]) != len(rows["transfer"]):
            raise ValueError("OCR probe must preserve document count")
    result = {
        "hashes": {
            s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in paths.items()
        },
        "labels": labels,
        "epochs": args.epochs,
        "device": args.device,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "ocr_changed": sum(
            a["text"] != b["text"]
            for a, b in zip(rows["transfer"], rows.get("ocr", []))
        ),
        "models": {},
    }
    for seed in args.seeds:
        result["models"][seed] = run_seed(args, seed, rows, labels)
        (args.out / "metrics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2)
        )


if __name__ == "__main__":
    main()
