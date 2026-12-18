"""Local, single-thread evaluation of the two T4 jobs. C200 is diagnostic only."""

import json
import time
from statistics import median

import micro_prepare as prep
import micro_train as train
import paired_v3_train as paired
import scraber80
import tcn
import torch
from colab_disputes_train import checkpoint_sha


def load(spec, quantized=False):
    model = train.build(spec["width"], spec["scaled"])
    model.load_state_dict(spec["state"])
    model.eval()
    if quantized:
        # Exclude MuReadout: replacing it with a Linear would discard the width divisor.
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
    return model


def features(text, labels, guided):
    offsets, ids, _ = paired.encode(text, 6)
    hints = (
        paired.evidence(text, offsets, labels) if guided else torch.zeros(len(ids), 630)
    )
    return offsets, (
        torch.tensor([ids]),
        hints.float()[None],
        torch.ones(1, len(ids), dtype=torch.bool),
    )


@torch.inference_mode()
def measure(model, rows, labels, guided=True):
    official, inventory = scraber80.inventory()
    meter = scraber80.Metrics(official)
    durations = []
    cues = correct = joint = 0
    for i in [*range(8), *range(len(rows))]:
        row = rows[i]
        start = time.perf_counter_ns()
        offsets, inputs = features(row["text"], labels, guided)
        logits, ptr = model(*inputs)
        pred = {
            (offsets[a][0], offsets[b - 1][1], labels[k])
            for a, b, k in tcn.spans(logits[0].argmax(-1).tolist())
            if labels[k] in official
        }
        selected = ptr[0].argmax(-1).tolist()
        durations.append((time.perf_counter_ns() - start) / 1e6)
        if len(durations) <= 8:
            continue
        gold = scraber80.project(row, official, inventory)
        meter.add(gold, pred)
        targets = prep.pointer_targets(gold, offsets).tolist()
        for e in gold["entities"]:
            a, b, k = e["start"], e["end"], e["type"]
            index = next((j for j, (l, r) in enumerate(offsets) if l <= a < r), None)
            if index is not None and targets[index] >= 0:
                cues += 1
                if selected[index] == targets[index]:
                    correct += 1
                    joint += int((a, b, k) in pred)
    timings = sorted(durations[8:])
    return {
        **meter.report(),
        "p50": median(timings),
        "p95": timings[int(0.95 * len(timings))],
        "cues": cues,
        "cue_correct": correct,
        "exact_and_cue": joint,
    }


def main():
    torch.set_num_threads(1)
    manifest = json.loads((prep.OUT / "manifest.json").read_text())
    labels = manifest["labels"]
    if (
        manifest["sha256"] != train.TRAIN_SHA
        or paired.file_hash(prep.OUT / "train.pt") != train.TRAIN_SHA
    ):
        raise ValueError("Training tensor digest mismatch")
    paths = {s: paired.C200 / f"{s}.jsonl" for s in ("dev", "blind")}
    split = {
        s: list(map(json.loads, path.read_text().splitlines()))
        for s, path in paths.items()
    }
    seen = {
        scraber80.text_hash(json.loads(line)["text"])
        for line in (paired.C200 / "train.jsonl").read_text().splitlines()
    }
    for rows in split.values():
        keys = {scraber80.text_hash(r["text"]) for r in rows}
        if keys & seen or len(keys) != len(rows):
            raise ValueError("Duplicate train or control text")
        seen.update(keys)
    configs = {}
    report = {
        "hashes": {k: paired.file_hash(p) for k, p in paths.items()},
        "runs": {},
        "control": {},
    }
    for width in (128, 256):
        path = prep.OUT / f"w{width}.pt"
        report["hashes"][path.name] = checkpoint_sha(path)
        job = torch.load(path, map_location="cpu", weights_only=True)
        assert (
            job["train"] == train.TRAIN_SHA
            and job["steps"] == 768
            and "T4" in job["gpu"]
        )
        for spec in job["models"]:
            key = f"{width}-{'mup' if spec['scaled'] else 'adam'}-{spec['lr']}"
            configs[key] = spec
            m = measure(load(spec), split["dev"], labels)
            report["runs"][key] = {
                **{k: v for k, v in spec.items() if k != "state"},
                "dev": m,
            }
            print(key, "dev Q", round(m["Q"], 4), flush=True)

    def best(prefix):
        return max(
            (k for k in configs if k.startswith(prefix)),
            key=lambda k: report["runs"][k]["dev"]["Q"],
        )

    donor = best("128-mup")
    selected = {
        "donor": donor,
        "transfer": donor.replace("128", "256"),
        "wide": best("256-mup"),
        "adam": best("256-adam"),
    }
    report["selected"] = selected
    for key in dict.fromkeys(selected.values()):
        report["control"][key] = measure(load(configs[key]), split["blind"], labels)
    for name in ("donor", "transfer"):
        key = selected[name]
        spec = configs[key]
        report["control"][key + "-no-rules"] = measure(
            load(spec), split["blind"], labels, False
        )
        report["control"][key + "-int8"] = measure(
            load(spec, True), split["blind"], labels
        )
    with (prep.OUT / "results.json").open("x") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    for key, m in report["control"].items():
        print(
            key,
            round(m["Q"], 4),
            round(m["exact_f1"], 4),
            round(m["p95"], 3),
            m["cue_correct"],
            m["exact_and_cue"],
            m["cues"],
        )


if __name__ == "__main__":
    main()
