"""Train grouped out-of-fold LexTCN scorers and one deployable cascade."""

import json
import random
import time

import joblib
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import c200_model
import cycle_lex
import lexv2
import rush_engine
import tcn
from c200_data import OUT, file_hash, rows
from lex_features import encode

LABELS = lexv2.LABELS
EPOCHS = 3


def load_sparse(path, *, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["labels"] != LABELS:
        raise ValueError("Inventory mismatch")
    net = lexv2.build("sparse").eval()
    net.load_state_dict(state["weights"])
    net.to(device)

    @torch.inference_mode()
    def predict(text):
        offsets, x, c = encode(text, 6)
        tags = (
            lexv2.forward(net, torch.tensor([x], device=device), torch.tensor([c], device=device))[0]
            .argmax(-1)
            .tolist()
        )
        return {
            (offsets[a][0], offsets[b - 1][1], LABELS[k]) for a, b, k in tcn.spans(tags)
        }

    return predict


def load_engine(*, device="cpu"):
    engine = rush_engine.Engine()
    engine._sparse = load_sparse(OUT / "sparse.pt", device=device)
    return engine


def fit_sparse(path, items, indices, sha, fold):
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if (state["sha"], state["fold"], state["epochs"], state["n"]) != (
            sha,
            fold,
            EPOCHS,
            len(indices),
        ):
            raise ValueError(path)
        return
    torch.manual_seed(42)
    net = lexv2.build("sparse").cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    rng = random.Random(42)
    rng.shuffle(indices)
    indices.sort(key=lambda i: len(items[i][-1]))
    batches = [indices[i : i + 128] for i in range(0, len(indices), 128)]
    losses = []
    for epoch in range(EPOCHS):
        rng.shuffle(batches)
        total = 0
        for batch in batches:
            x, c, y = [
                pad_sequence(
                    col, batch_first=True, padding_value=-100 if j == 2 else 0
                ).cuda()
                for j, col in enumerate(zip(*(items[i] for i in batch), strict=True))
            ]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(lexv2.forward(net, x, c).transpose(1, 2), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.detach()
        losses.append(float(total) / len(batches))
        print(path.name, epoch + 1, losses[-1], flush=True)
    if not torch.isfinite(total):
        raise ValueError("Nonfinite loss")
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "sha": sha,
            "fold": fold,
            "epochs": EPOCHS,
            "n": len(indices),
            "labels": LABELS,
            "losses": losses,
            "weights": net.cpu().state_dict(),
        },
        tmp,
    )
    tmp.replace(path)


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    manifest = json.loads((OUT / "manifest.json").read_text())
    sha = file_hash(OUT / "train.jsonl")
    if manifest["train_sha"] != sha or manifest["labels"] != LABELS:
        raise ValueError("Training file mismatch")
    dest = OUT / "verifier.joblib"
    if dest.exists():
        raise FileExistsError(dest)
    classes = {k: i for i, k in enumerate(LABELS)}
    data = list(rows(OUT / "train.jsonl"))
    random.Random(42).shuffle(data)
    items = []
    for r in data:
        items.append(cycle_lex.item(r, classes))
        if len(items) % 50000 == 0:
            print("encoded", len(items), flush=True)
    for fold in (0, 1):
        fit_sparse(
            OUT / f"oof{fold}.pt",
            items,
            [i for i, r in enumerate(data) if r["fold"] != fold],
            sha,
            fold,
        )
    fit_sparse(OUT / "sparse.pt", items, list(range(len(items))), sha, None)
    del items
    experts = [load_sparse(OUT / f"oof{i}.pt") for i in (0, 1)]
    engine = rush_engine.Engine()

    def stream():
        for i, row in enumerate(data):
            if i % 25000 == 0:
                print("oof", i, flush=True)
            engine._sparse = experts[row["fold"]]
            yield row

    model, stats = c200_model.fit(stream(), engine)
    if not model.fitted or stats["docs_visited"] != manifest["documents"]:
        raise ValueError(stats)
    joblib.dump(model, dest)
    stats.update(
        sha=sha,
        seconds=time.monotonic() - start,
        device=torch.cuda.get_device_name(),
        verifier_sha=file_hash(dest),
        sparse_sha=file_hash(OUT / "sparse.pt"),
    )
    (OUT / "training.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
