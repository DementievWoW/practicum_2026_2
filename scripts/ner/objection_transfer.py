"""Replay selected frozen arms on the previously seen all-class C200 diagnostic."""

import json

import joblib
import torch

import objection_run as trial
import scraber80


def main():
    torch.set_num_threads(1)
    root = trial.OUT / "trial-v2"
    spec = json.loads((root / "frozen.json").read_text())["arms"]
    engine = trial.c200_train.load_engine()
    directory = trial.v6_restore.c200.DIRECTORY
    verifier = joblib.load(directory / "verifier.joblib")
    rows = list(map(json.loads, (directory / "blind.jsonl").read_text().splitlines()))
    pools = [trial.propose(row["text"], engine, verifier) for row in rows]
    report = {}
    for arm in ("base", "logit-wide", "bert-wide", "bert-object"):
        pred = None if arm == "base" else trial.models.load(arm, root)
        meter = scraber80.Metrics(trial.LABELS)
        for row, p in zip(rows, pools, strict=True):
            ans = p[0]
            if pred and p[2]:
                values = pred(trial.design(row["text"], p, arm))
                ans = p[1] | trial.v3_run.intervals(
                    dict(zip(p[2], values, strict=True)), spec[arm]["threshold"]
                )
            meter.add(row, ans)
        report[arm] = meter.report()
        print(arm, report[arm]["Q"], report[arm]["TP"], report[arm]["FP"], flush=True)
    with (root / "transfer.json").open("x") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
