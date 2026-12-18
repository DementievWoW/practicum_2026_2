"""Matched arbitration trial on a synthetic context challenge (not official Score)."""

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from statistics import median

import joblib
import numpy as np
import torch

import c200_train
import objection_features as expert
import objection_models as models
import scraber80
import v3_run
import v6_restore

OUT = scraber80.ROOT / "experiments/ner/ml_scraber/objections"
ARMS = [
    f"{model}-{view}"
    for model in ("logit", "bert")
    for view in ("local", "wide", "object")
]
LABELS = scraber80.inventory()[0]


def overlaps(first, second):
    return first[0] < second[1] and second[0] < first[1]


def propose(text, engine, verifier):
    raw = list(v6_restore.pii_rules.scan(text))
    fixed = v6_restore.rules3(text, raw)
    e8, sparse = v6_restore.evidence(text, engine, verifier, LABELS, fixed)
    base = v6_restore.c200.select(
        fixed, e8, sparse, v6_restore.ORIGINAL_THRESHOLDS, "sparse"
    )
    fresh = expert.proposals(text)
    for m in re.finditer(r"«([^«»\n]{1,120})»", text):
        value = m[1]
        a, b = m.span(1)
        if "@" in value:
            kinds = ["EMAIL"]
        elif value.startswith("+"):
            kinds = ["ТЕЛЕФОН"]
        elif re.fullmatch(r"\d{1,4}[-./]\d{1,2}[-./]\d{1,4}", value):
            kinds = ["ДАТА_РОЖДЕНИЯ"]
        elif re.fullmatch(r"\d{1,2}[-./]\d{2,4}", value):
            kinds = ["КАРТА_СРОК"]
        else:
            kinds = ["ЛОГИН", "ТОКЕН"]
        fresh.update((a, b, k) for k in kinds)
    # Route only candidate-bearing disputes. Leave other baseline spans alone.
    contested = {k for k in base if any(overlaps(k, s) for s in fresh)}
    spans = sorted(s for s in (fresh | contested) if s[2] in LABELS)
    votes = {
        k: {
            "base": float(k in base),
            "rules": float(k in fixed),
            "e8": e8.get(k, 0.0),
            "sparse": sparse.get(k, 0.0),
            "proposal": float(k in fresh),
        }
        for k in spans
    }
    return base, base - contested, spans, votes


def design(text, proposal, arm):
    _, _, spans, votes = proposal
    out = []
    for k in spans:
        a, b, kind = k
        local = expert.window(text, a, b, False)
        left, v = local.split("[C]", 1)
        v, right = v.split("[/C]", 1)
        fields = expert.evidence(
            left + v + right, len(left), len(left) + len(v), kind, False
        )
        if arm.endswith("-object"):
            fields = expert.evidence(text, a, b, kind, True)
        out.append(
            {
                "text": local
                if arm.endswith("-local")
                else expert.window(text, a, b, True),
                "type": kind,
                "evidence": {**fields, **votes[k]},
            }
        )
    return out


def run():
    torch.set_num_threads(1)
    engine = c200_train.load_engine()
    verifier = joblib.load(v6_restore.c200.DIRECTORY / "verifier.joblib")
    dest = OUT / "trial-v2"
    dest.mkdir(exist_ok=False)

    def dataset(split):
        from objection_data import FAMILIES

        excluded = {
            family
            for family, role, _ in FAMILIES[split]
            if role in ("PERSON", "BIRTH_PLACE")
        }
        mapping = {
            "LOGIN": "ЛОГИН",
            "TOKEN": "ТОКЕН",
            "BIRTH_DATE": "ДАТА_РОЖДЕНИЯ",
            "CARD_EXPIRY": "КАРТА_СРОК",
            "EMAIL": "EMAIL",
            "PHONE": "ТЕЛЕФОН",
        }
        rows = [
            json.loads(l) for l in (OUT / f"{split}.jsonl").read_text().splitlines()
        ]
        rows = [r for r in rows if r["family"] not in excluded]
        for r in rows:
            for e in r["entities"]:
                e["type"] = mapping[e["type"]]
        return rows

    def prepare(rs):
        return [propose(r["text"], engine, verifier) for r in rs]

    def gold(row):
        return {(e["start"], e["end"], e["type"]) for e in row["entities"]}

    def table(rs, ps, arm):
        return [
            dict(x, y=int(k in gold(r)))
            for r, p in zip(rs, ps, strict=True)
            for k, x in zip(p[2], design(r["text"], p, arm), strict=True)
        ]

    def decide(p, values, t):
        return p[1] | v3_run.intervals(dict(zip(p[2], values, strict=True)), t)

    def metric(rs, preds, ps):
        m = scraber80.Metrics(LABELS)
        changes = Counter()
        for r, pred, p in zip(rs, preds, ps, strict=True):
            m.add(r, pred)
            g = gold(r)
            base = p[0]
            changes["new_tp"] += len((pred - base) & g)
            changes["lost_tp"] += len((base - pred) & g)
            changes["removed_fp"] += len((base - pred) - g)
            changes["new_fp"] += len((pred - base) - g)
        report = m.report()
        per = report["per_class"]
        active = [x["Q"] for x in per.values() if x["gold"] or x["pred"]]
        report.update(changes=changes, Q_active=sum(active) / max(1, len(active)))
        return report

    fit, cal = dataset("fit"), dataset("cal")
    fp, cp = prepare(fit), prepare(cal)
    thresholds = {}
    audit = {}
    for arm in ARMS:
        features = table(fit, fp, arm)
        predict = models.fit(
            features, arm, dest, epochs=3, device="cuda", batch_size=32
        )
        rows = [
            x for r, p in zip(cal, cp, strict=True) for x in design(r["text"], p, arm)
        ]
        vals = predict(rows)
        groups = np.split(vals, np.cumsum([len(p[2]) for p in cp])[:-1])
        grid = []
        for t in (0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95):
            m = metric(
                cal, [decide(p, v, t) for p, v in zip(cp, groups, strict=True)], cp
            )
            grid.append((m["Q_active"], -m["FP"], t))
        thresholds[arm] = max(grid)[2]
        audit[arm] = {
            "train_candidates": len(features),
            "positive": sum(r["y"] for r in features),
            "threshold": thresholds[arm],
        }
        print(arm, audit[arm], flush=True)
    hashes = {
        split: hashlib.sha256((OUT / f"{split}.jsonl").read_bytes()).hexdigest()
        for split in ("fit", "cal", "final")
    }
    (dest / "frozen.json").write_text(
        json.dumps({"arms": audit, "hashes": hashes}, indent=2)
    )
    final = dataset("final")
    ps = prepare(final)
    report = {
        "routed": sum(bool(p[2]) for p in ps),
        "documents": len(ps),
        "base": metric(final, [p[0] for p in ps], ps),
    }
    for arm in ["base", *ARMS]:
        preds = []
        times = []
        predict = None if arm == "base" else models.load(arm, dest)
        for i in [*range(5), *range(len(final))]:
            text = final[i]["text"]
            start = time.perf_counter_ns()
            if arm == "base":
                pred = v6_restore.predict(
                    text,
                    engine,
                    verifier,
                    LABELS,
                    v6_restore.ORIGINAL_THRESHOLDS,
                    "integration",
                )
            else:
                p = propose(text, engine, verifier)
                pred = (
                    decide(p, predict(design(text, p, arm)), thresholds[arm])
                    if p[2]
                    else p[0]
                )
            times.append((time.perf_counter_ns() - start) / 1e6)
            preds.append(pred)
        m = metric(final, preds[5:], ps)
        m["p95_ms"] = float(np.percentile(times[5:], 95))
        m["p50_ms"] = median(times[5:])
        report[arm] = m
        print(
            "final",
            arm,
            m["Q_active"],
            m["exact_f1"],
            m["changes"],
            m["p95_ms"],
            flush=True,
        )
    (dest / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
