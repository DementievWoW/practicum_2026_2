"""Measure both frozen Micro widths with the rule input present and zeroed on the same texts."""
import argparse
import multiprocessing as mp
from pathlib import Path

import torch

import cpu90_ensemble_cli as cli
from cpu90_external_overlap import rows, digest
from cpu90_fusion_cache import KNOWN
from cpu90_generalization_gate import DATA, PANELS
from cpu90_images import Scores, text_iou
from cpu90_sol_audit import load, save
import paired_v3_train as paired
import tcn


@torch.inference_mode()
def predict(row):
    text = row["text"]
    offsets, ids, _ = paired.encode(text, 6)
    if not 0 < len(ids) <= 512 or offsets[0] == (0, 0):
        raise ValueError(f'Unsupported length for {row["id"]}')
    inputs = torch.tensor([ids])
    mask = torch.ones(1, len(ids), dtype=torch.bool)
    hints = paired.evidence(text, offsets, labels).float()[None]
    gold = [(e["type"], (e["start"], e["end"])) for e in row["entities"]]
    result = {}
    for width, model in models.items():
        for key, features in (("guided", hints), ("zeroed", torch.zeros_like(hints))):
            logits, _ = model(inputs, features, mask)
            tags = logits[0].softmax(-1).argmax(-1).tolist()
            spans = [(offsets[a][0], offsets[b-1][1], labels[i])
                     for a, b, i in tcn.spans(tags) if labels[i] in categories]
            result[width, key] = [(k, (a, b)) for a, b, k in sorted(spans)]
    return gold, result


def evaluate(pool, name, reference):
    source = KNOWN.get(name, DATA / f"{name}.jsonl")
    if digest(source) != reference["frozen"]["input"]["source_sha256"]:
        raise ValueError(f"{name} inputs changed")
    meters = {(width, key): Scores() for width in models for key in ("guided", "zeroed")}
    for gold, pred in pool.imap(predict, rows(source), chunksize=5):
        for key, spans in pred.items():
            meters[key].add(gold, spans, text_iou)
    scores = {}
    for width in models:
        ref = reference["arms"]["micro"+str(width)]["text"]
        stats = {k: meters[width, k].report() for k in ("guided", "zeroed")}
        if stats["guided"] != ref:
            raise ValueError(f"Different Micro-{width} predictions on {name}")
        stats["guidance_gain_pp"] = 100*(ref["Q_active"] - stats["zeroed"]["Q_active"])
        scores[str(width)] = stats
        print(name, width, *(round(stats[k]["Q_active"]*100, 2) for k in ("guided", "zeroed")), flush=True)
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    categories = cli.rt.categories()
    networks, labels = cli.load_micro((128, 256))
    models = dict(zip((128, 256), networks, strict=True))
    reference = load(DATA / "results.json")["results"]
    with mp.get_context("fork").Pool(cli.rt.available_cpus()) as workers:
        panels = {k: evaluate(workers, k, reference[k]) for k in PANELS}
    save(args.out, dict(panels=panels, results_sha256=digest(DATA / "results.json"),
                        cli_sha256=digest(Path(cli.__file__)), script=digest(Path(__file__))))
