"""Matched LexTCN runs on strict synthetic training data only."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import pii_rules
import tcn
import torch
from lex_features import encode
from lex_run import Lex
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def make_model(count):
    model = Lex(11)
    model.out = nn.Linear(model.out.in_features, 2 * count + 1)
    return model


def item(row, classes):
    offsets, ids, chars = encode(row["text"], 6)
    y = torch.zeros(len(ids), dtype=torch.long)
    for e in row["entities"]:
        if e["type"] not in classes:
            continue
        tag = 1 + classes[e["type"]] * 2
        for i, (a, b) in enumerate(offsets):
            if a < e["end"] and e["start"] < b:
                # Affixes sharing one token cannot both be supervised.
                y[i] = tag if y[i] == 0 else -100
                tag = 2 + classes[e["type"]] * 2
    return torch.tensor(ids), torch.tensor(chars), y


def train(args):
    names = list(json.loads((args.data / "labels.json").read_text()).values())
    assert len(names) == 70
    data = (args.data / "train.jsonl").read_bytes()
    rows = list(map(json.loads, data.splitlines()))
    args.out.mkdir(exist_ok=True, parents=True)
    for count, hard in [(51, False), (70, False), (70, True)]:
        path = args.out / f"lex-{count}{'-hard' if hard else ''}.pt"
        if path.exists():
            raise FileExistsError(path)
        start = time.monotonic()
        labels = names[:count]
        classes = {k: i for i, k in enumerate(labels)}
        torch.manual_seed(42)
        model = make_model(count).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        if not hard:
            items = [item(r, classes) for r in rows]
            batches = []
            order = sorted(range(len(rows)), key=lambda i: len(items[i][2]))
            for i in range(0, len(order), 128):
                idx = order[i : i + 128]
                tensors = [
                    pad_sequence(
                        col, batch_first=True, padding_value=-100 if j == 2 else 0
                    ).to(args.device)
                    for j, col in enumerate(zip(*(items[n] for n in idx), strict=True))
                ]
                batches.append((idx, tensors))
            del items
        weights = []
        for row in rows:
            if hard:
                gold = {
                    (e["start"], e["end"], e["type"])
                    for e in row["entities"]
                    if e["type"] in names[:51]
                }
                found = {
                    (c.start, c.end, c.type)
                    for c in pii_rules.select(pii_rules.scan(row["text"]))
                }
            weights.append(2 if hard and found != gold else 1)
        batch_weights = [
            torch.tensor([weights[n] for n in idx], device=args.device)[:, None]
            for idx, _ in batches
        ]
        losses = []
        for epoch in range(args.epochs):
            total = 0
            for i in torch.randperm(len(batches)).tolist():
                x, c, y = batches[i][1]
                optimizer.zero_grad(set_to_none=True)
                z = model(x, c)
                loss = F.cross_entropy(z.transpose(1, 2), y, reduction="none")
                w = batch_weights[i]
                loss = (loss * w).sum() / (w * (y != -100)).sum()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.detach()
            losses.append(float(total) / len(batches))
            print(path.name, epoch + 1, losses[-1], flush=True)
        torch.save(
            {
                "weights": model.cpu().state_dict(),
                "labels": labels,
                "loss": losses,
                "upweighted": weights.count(2),
                "seconds": time.monotonic() - start,
                "train_sha": hashlib.sha256(data).hexdigest(),
            },
            path,
        )


def load(out, count, hard=False):
    ckpt = torch.load(
        out / f"lex-{count}{'-hard' if hard else ''}.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = make_model(count).eval()
    model.load_state_dict(ckpt["weights"])

    @torch.inference_mode()
    def predict(text):
        offsets, ids, chars = encode(text, 6)
        tags = model(torch.tensor([ids]), torch.tensor([chars]))[0].argmax(-1).tolist()
        return {
            (offsets[a][0], offsets[b - 1][1], ckpt["labels"][k])
            for a, b, k in tcn.spans(tags)
        }

    return predict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("experiments/ner/cycle/data"))
    p.add_argument("--out", type=Path, default=Path("experiments/ner/cycle/lex"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=6)
    torch.set_num_threads(1)
    train(p.parse_args())
