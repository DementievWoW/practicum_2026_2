"""Freeze on Lex51, then evaluate once on the independent synthetic benchmark."""

import argparse
import hashlib
import json
import math
import random
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import pii_rules
import torch
import v3_fields
import v3_gpu
import v3_lexicon
from lex51_run import DEFAULT_DATA, DEFAULT_OUT, ROOT, Evidence, read_classes, resolve
from lex_run import Lex, benchmark, metrics
from lex_speed import compact
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

BASE = ROOT / "experiments/ner"
OUT = BASE / "v3-results"
LABELS = read_classes()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    return list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))


def key(c):
    return c.start, c.end, c.type


def probability(model, feats):
    weights = model["coef"]
    z = model["intercept"] + sum(
        weights.get(f"{name}={v}", 0)
        if isinstance(v, str)
        else v * weights.get(name, 0)
        for name, v in feats.items()
    )
    return 1 / (1 + math.exp(-max(-50, z)))


def intervals(scores, threshold):
    # Maximize total surplus over the dev-selected confidence threshold.
    ordered = sorted(
        (b, a, k, p - threshold) for (a, b, k), p in scores.items() if p > threshold
    )
    ends = []
    best = [0.0]
    links = []
    for b, a, _, weight in ordered:
        prev = bisect_right(ends, a)
        take = best[prev] + weight > best[-1]
        links.append(prev if take else None)
        best.append(best[prev] + weight if take else best[-1])
        ends.append(b)
    result = set()
    i = len(links)
    while i:
        prev = links[i - 1]
        if prev is None:
            i -= 1
        else:
            b, a, k, _ = ordered[i - 1]
            result.add((a, b, k))
            i = prev
    return result


def pool(text, crf=None, net=None):
    raw = list(pii_rules.scan(text))
    candidates = defaultdict(dict)
    for src, items in [
        ("old", raw),
        ("field", v3_fields.proposals(text, raw)),
        ("lex", v3_lexicon.proposals(text, raw)),
    ]:
        for c in items:
            f = candidates[key(c)]
            f[src] = 1
            f["origin:" + c.rule] = 1
            if c.publish:
                f[src + "_ok"] = 1
            if c.anchor:
                f["anchor:" + c.anchor] = 1
            if c.checksum:
                f["check:" + c.checksum] = 1
    for src, fn in [("crf", crf), ("net", net)]:
        if fn:
            for span in fn(text):
                candidates[span][src] = 1
    for (a, b, k), f in candidates.items():
        f["type"] = k
        f["len"] = min(6, (b - a).bit_length())
        f["digits"] = int(text[a:b].isdigit())
    return candidates


def eligible(f):
    return any(f.get(k) for k in ("old_ok", "field_ok", "lex_ok", "crf", "net"))


def weighted(model, candidates):
    return {k: probability(model, f) for k, f in candidates.items() if eligible(f)}


def fit(rows, pools, seed):
    x, y = [], []
    for r, cs in zip(rows, pools, strict=True):
        gold = {(e["start"], e["end"], e["type"]) for e in r["entities"]}
        for k, f in cs.items():
            if eligible(f):
                x.append(f)
                y.append(k in gold)
    vec = DictVectorizer()
    clf = LogisticRegression(max_iter=500, random_state=seed).fit(
        vec.fit_transform(x), y
    )
    return {
        "coef": dict(zip(vec.feature_names_, clf.coef_[0].tolist(), strict=True)),
        "intercept": float(clf.intercept_[0]),
        "samples": len(y),
        "correct": sum(y),
    }


def calibrate(rows, pools, model, fp_limit):
    scores = [weighted(model, cs) for cs in pools]
    grid = []
    for i in range(1, 20):
        t = i / 20
        m = metrics(rows, [intervals(sc, t) for sc in scores], LABELS)
        grid.append((t, m["empty_fp"], m["q_supported"]))
    model["grid"] = grid
    model["threshold"] = max(
        grid, key=lambda r: (-max(0, r[1] - fp_limit), r[2], -r[1])
    )[0]


def old(text, crf, arb):
    ev = Evidence(
        {key(c): c for c in pii_rules.select(pii_rules.scan(text))}, crf(text)
    )
    fixed, keys = ev.contenders()
    return resolve(
        fixed, keys, [probability(arb, ev.features(k)) for k in keys], arb["threshold"]
    )


def load(seed):
    crf = Lex(8).eval()
    crf.load_state_dict(
        torch.load(
            DEFAULT_OUT / f"crf-{seed}.pt", map_location="cpu", weights_only=True
        )
    )
    models = {
        mode: v3_gpu.load(BASE / "v3-gpu" / f"{mode}-{seed}.pt")
        for mode in ("clean", "mixed")
    }
    for _, meta in models.values():
        if meta["train_sha256"] != sha(DEFAULT_DATA / "train.jsonl") or set(
            meta["labels"]
        ) != set(LABELS):
            raise ValueError("GPU checkpoint provenance mismatch")
    return compact(crf)[0], read(DEFAULT_OUT / f"arb-{seed}.json"), models


def methods(seed, config):
    crf, arb, models = load(seed)

    def combined(text, name, net):
        m = config[name]
        return intervals(weighted(m, pool(text, crf, net)), m["threshold"])

    def rules3(text):
        return intervals(
            {
                k: 1.0 if f.get("field_ok") or f.get("lex_ok") else 0.85
                for k, f in pool(text).items()
                if eligible(f)
            },
            0.5,
        )

    return {
        "rules": lambda text: {key(c) for c in pii_rules.select(pii_rules.scan(text))},
        "previous": lambda text: old(text, crf, arb),
        "rules3": rules3,
        "clean": models["clean"][0],
        "mixed": models["mixed"][0],
        "fast": lambda text: combined(text, "fast", None),
        "full": lambda text: combined(text, "full", models["mixed"][0]),
    }


def measure(rows, predictors):
    result = {}
    for name, fn in predictors.items():
        m = metrics(rows, [fn(r["text"]) for r in rows], LABELS)
        result[name] = m
        print(
            name,
            round(m["macro"], 4),
            round(m["q_supported"], 4),
            m["empty_fp"],
            flush=True,
        )
    return result


def inputs():
    files = [
        Path(__file__).with_name(f"{name}.py")
        for name in (
            "v3_run",
            "v3_gpu",
            "v3_ocr",
            "v3_fields",
            "v3_lexicon",
            "lex_speed",
            "lex_run",
            "lex51_run",
            "pii_rules",
            "pii_checks",
            "lex51_ocr",
            "pii_names",
            "lex_features",
            "tcn",
            "corpus",
        )
    ]
    files.extend(
        DEFAULT_DATA / f"{part}.jsonl"
        for part in ("train", "arb_train", "dev", "transfer")
    )
    for seed in v3_gpu.SEEDS:
        files.extend(
            [
                DEFAULT_OUT / f"crf-{seed}.pt",
                DEFAULT_OUT / f"arb-{seed}.json",
                OUT / f"v3-{seed}.json",
            ]
        )
        files.extend(
            BASE / "v3-gpu" / f"{mode}-{seed}.pt" for mode in ("clean", "mixed")
        )
    files.append(BASE / "v3-blind/manifest.json")
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def freeze():
    arb_rows, dev, diag = [
        read_rows(DEFAULT_DATA / f"{s}.jsonl") for s in ("arb_train", "dev", "transfer")
    ]
    history = read(DEFAULT_OUT / "metrics.json")["models"]
    for seed in v3_gpu.SEEDS:
        crf, _, nets = load(seed)
        target = history[str(seed)]["scores"]["dev"]["calibrated"]["empty_fp"]
        config = {}
        for name, net in [("fast", None), ("full", nets["mixed"][0])]:
            model = fit(arb_rows, (pool(r["text"], crf, net) for r in arb_rows), seed)
            calibrate(dev, (pool(r["text"], crf, net) for r in dev), model, target)
            config[name] = model
        write(OUT / f"v3-{seed}.json", config)
        predictors = methods(seed, config)
        print("diagnostic", seed, flush=True)
        results = measure(diag, predictors)
        if (
            abs(
                results["previous"]["macro"]
                - history[str(seed)]["scores"]["transfer"]["calibrated"]["macro"]
            )
            > 1e-8
        ):
            raise ValueError("Reference scores did not reproduce")
        write(OUT / f"diagnostic-{seed}.json", results)
    write(OUT / "freeze.json", inputs())


def final():
    if read(OUT / "freeze.json") != inputs():
        raise ValueError("Frozen code or checkpoints changed")
    file = BASE / "v3-blind/blind.jsonl"
    if sha(file) != "eff827254a3ea241a9a68e6926a7551affee55f3e41d72a3dde56d1a7be117b3":
        raise ValueError("Unexpected blind split digest")
    rows = read_rows(file)
    random.Random(2026).shuffle(rows)
    if {e["type"] for r in rows for e in r["entities"]} != set(LABELS):
        raise ValueError("Incomplete blind taxonomy")
    seen = {
        r["text"].casefold().strip()
        for split in ("train", "arb_train", "dev", "transfer")
        for r in read_rows(DEFAULT_DATA / f"{split}.jsonl")
    }
    if any(r["text"].casefold().strip() in seen for r in rows):
        raise ValueError("Document leak")
    for seed in v3_gpu.SEEDS:
        predictors = methods(seed, read(OUT / f"v3-{seed}.json"))
        print("blind", seed, flush=True)
        results = measure(rows, predictors)
        for run in range(3):
            names = list(predictors)
            for name in names[run:] + names[:run]:
                results[name].setdefault("cpu", []).append(
                    benchmark(predictors[name], rows)
                )
        crf, _, nets = load(seed)
        for name, net in [("fast", None), ("full", nets["mixed"][0])]:
            pools = [pool(r["text"], crf, net) for r in rows]
            for stage in ("raw", "eligible"):
                preds = [
                    {k for k, f in cs.items() if stage == "raw" or eligible(f)}
                    for cs in pools
                ]
                results[name][stage] = metrics(rows, preds, LABELS)[
                    "counts_gold_pred_tp"
                ]
        write(OUT / f"blind-{seed}.json", results)
    import v3_ocr

    images = OUT / "ocr"
    images.mkdir(exist_ok=True)
    # One example per class where possible, then fill to 60 in shuffled order.
    panel = []
    for label in LABELS:
        if not any(e["type"] == label for r in panel for e in r["entities"]):
            panel.append(
                next(r for r in rows if any(e["type"] == label for e in r["entities"]))
            )
    panel.extend([r for r in rows if r not in panel][: 60 - len(panel)])
    write(
        OUT / "ocr.json",
        v3_ocr.evaluate(panel, methods(42, read(OUT / "v3-42.json")), images),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["freeze", "final"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    if (OUT / "blind-42.json").exists():
        raise FileExistsError("Archive prior evaluation before replaying")
    (freeze if args.stage == "freeze" else final)()
