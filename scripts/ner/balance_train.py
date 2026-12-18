"""Training-only matched NONE-loss ablations. Never calibrate or evaluate here.

B0: original pooled entity/quality loss; B1..B5:
label-split losses with negative mass .15, .30, .50, .65, .80. B6: B3 with
dynamic hardest-half negatives. Optional B7: B3 with a shared nonlinear
projection of the same hashed observable (including contextual) features.
Negative weights multiply BOTH negative entity BCE and negative quality MSE;
they are loss weights, not sampling ratios. Type and offsets are positive-only.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import none_heads


OUT = Path(__file__).resolve().parents[2] / "experiments/ner/ml_scraber/balance"
ARMS = {
    "B0": {"negative_weight": 1.0, "pooled": True},
    "B1": {"negative_weight": 0.15},
    "B2": {"negative_weight": 0.30},
    "B3": {"negative_weight": 0.50},
    "B4": {"negative_weight": 0.65},
    "B5": {"negative_weight": 0.80},
    "B6": {"negative_weight": 0.50, "hard_fraction": 0.5},
    "B7": {"negative_weight": 0.50, "projection": 64},
}
COMPARISONS = {
    "B0": "B3", "B1": "B3", "B2": "B3", "B4": "B3",
    "B5": "B3", "B6": "B3", "B7": "B3",
}


class ProjectedHeads(nn.Module):
    """Shared GELU projection; same features, targets and loss as B3."""

    def __init__(self, hidden=64):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(65536, hidden))
        self.bias = nn.Parameter(torch.zeros(hidden))
        nn.init.normal_(self.weight, std=0.02)
        self.heads = nn.Linear(hidden, 82)
        nn.init.zeros_(self.heads.weight)
        nn.init.zeros_(self.heads.bias)

    def forward(self, matrix):
        device = self.weight.device
        hidden = F.embedding_bag(
            torch.as_tensor(matrix.indices, dtype=torch.long, device=device),
            self.weight,
            torch.as_tensor(matrix.indptr, dtype=torch.long, device=device),
            per_sample_weights=torch.as_tensor(matrix.data, device=device),
            mode="sum", include_last_offset=True,
        )
        z = self.heads(F.gelu(hidden + self.bias))
        return z[:, 0], z[:, 1:71], z[:, 71:76], z[:, 76:81], z[:, 81]


def training_loss(outputs, types, ds, de, ious, config):
    """Return differentiable loss and number of retained negative rows.

    Each split term is its own label-conditional mean, not a weighted pooled
    mean. Empty splits contribute zero. Mining uses detached entity BCE
    (monotonic in negative entity logits), with original row order for ties.
    """
    entity, kind, start, end, quality = outputs
    positive = types >= 0
    negative = ~positive
    if config.get("hard_fraction") is not None:
        indices = negative.nonzero(as_tuple=True)[0]
        count = math.ceil(len(indices) * config["hard_fraction"])
        rank = torch.argsort(entity.detach()[indices], descending=True, stable=True)
        negative = torch.zeros_like(negative)
        negative[indices[rank[:count]]] = True

    def average(values, mask):
        return values[mask].sum() / mask.sum().clamp_min(1)

    bce = F.binary_cross_entropy_with_logits(
        entity, positive.to(entity.dtype), reduction="none"
    )
    mse = (quality.sigmoid() - ious.to(quality.dtype)).square()
    if config.get("pooled"):
        binary = bce.mean() + mse.mean()
    else:
        binary = (1 - config["negative_weight"]) * average(bce + mse, positive) + config["negative_weight"] * average(
            bce + mse, negative
        )
    classification = (
        F.cross_entropy(kind[positive], types[positive], reduction="sum")
        + F.cross_entropy(start[positive], ds[positive] + 2, reduction="sum")
        + F.cross_entropy(end[positive], de[positive] + 2, reduction="sum")
    ) / positive.sum().clamp_min(1)
    return binary + classification, negative.sum()


def prepare_blocks(samples, encode, batch_size=512):
    """Cache samples once, preserving fixed positive/negative order per block.

    Every source sample appears exactly once per epoch. No arm-specific
    resampling, skipped batches, or changes in optimizer update count.
    Targets remain on CPU until their block is used.
    """
    import itertools

    blocks, counts = [], Counter()
    digest = hashlib.sha256()
    iterator = iter(samples)
    while batch := list(itertools.islice(iterator, batch_size)):
        batch = [row for row in batch if row[1] >= 0] + [
            row for row in batch if row[1] < 0
        ]
        features, k, a, b, q = zip(*batch, strict=True)
        counts.update(
            "negative" if t < 0 else "near" if x or y else "exact"
            for t, x, y in zip(k, a, b, strict=True)
        )
        mat = encode(features)
        targets = (torch.tensor(k), torch.tensor(a), torch.tensor(b),
                   torch.tensor(q, dtype=torch.float32))
        for array in (mat.indptr, mat.indices, mat.data):
            digest.update(str(array.dtype).encode())
            digest.update(array.tobytes())
        for target in targets:
            digest.update(target.numpy().tobytes())
        blocks.append((mat, *targets))
    if not blocks:
        raise ValueError("Empty training samples")
    counts["positive"] = counts["exact"] + counts["near"]
    counts["samples"] = counts["positive"] + counts["negative"]
    return blocks, dict(counts), digest.hexdigest()


def fit(blocks, counts, metadata, arm, device="cpu", epochs=3, seed=17, lr=0.01):
    """Train one arm from a fresh initialization on a fixed cached dataset."""
    if epochs not in (2, 3):
        raise ValueError("Use two or three epochs")
    config = dict(ARMS[arm])
    torch.manual_seed(seed)
    model = (ProjectedHeads(config["projection"]) if "projection" in config
             else none_heads.HeadModel()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    # A private generator isolates ordering from architecture initialization.
    generator = torch.Generator().manual_seed(seed)
    order_hash = hashlib.sha256()
    history = []
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        retained = torch.zeros((), dtype=torch.long, device=device)
        order = torch.randperm(len(blocks), generator=generator).tolist()
        order_hash.update(json.dumps(order, separators=(",", ":")).encode())
        for index in order:
            matrix, *targets = blocks[index]
            targets = [target.to(device) for target in targets]
            optimizer.zero_grad(set_to_none=True)
            value, kept = training_loss(model(matrix), *targets, config)
            if not torch.isfinite(value).item():
                raise ValueError(f"Nonfinite loss: {arm}, epoch {epoch + 1}")
            value.backward()
            optimizer.step()
            total += value.detach()
            retained += kept
        kept = int(retained.item())
        history.append({
            "epoch": epoch + 1, "mean_batch_loss": total.item() / len(blocks),
            "updates": len(blocks), "positive": counts["positive"],
            "available_negative": counts["negative"], "retained_negative": kept,
            "active_negative": kept if config["negative_weight"] else 0,
            "retained_negative_per_positive": kept / max(1, counts["positive"]),
        })
        print(arm, json.dumps(history[-1], sort_keys=True), flush=True)
    return {
        "format_version": 1, "arm": arm, "heads": model.cpu().state_dict(),
        "architecture": "shared_gelu" if "projection" in config else "linear",
        "config": config, "types": metadata["types"],
        "train": metadata["train"], "counts": dict(counts), "loss": history,
        "training": {
            **metadata, "seed": seed, "epochs": epochs, "lr": lr,
            "optimizer": "AdamW", "weight_decay": 0.01,
            "updates": epochs * len(blocks), "blocks": len(blocks),
            "order_sha256": order_hash.hexdigest(),
            "negative_per_positive": counts["negative"] / max(1, counts["positive"]),
            "negative_weight": config["negative_weight"],
            "loss_normalization": "pooled" if config.get("pooled") else "by_label",
            "mining_score": "detached_entity_logit" if arm == "B6" else None,
            "comparator": "B3" if arm != "B3" else None,
            "negative_nominal_mass": (counts["negative"] / counts["samples"]
                                      if config.get("pooled") else config["negative_weight"]),
            "evaluation_accessed": False,
        },
    }


def load_checkpoint(path, device="cpu"):
    """Return (eval-mode heads, checkpoint); performs no corpus access."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = (ProjectedHeads(config["projection"]) if "projection" in config
             else none_heads.HeadModel())
    model.load_state_dict(checkpoint["heads"])
    return model.to(device).eval(), checkpoint


def self_test():
    """Small CPU-only loss/mining/training checks, without importing none_run."""
    import io

    from sklearn.feature_extraction import FeatureHasher

    torch.set_num_threads(1)
    samples = [({"context:left": 1.0}, 0, 0, 0, 1.0),
               ({"context:right": 1.0}, 69, -1, 2, 0.6)] + [
                   ({f"negative:{i}": 1.0}, -1, 999, -999, 0.0)
                   for i in range(4)
               ]
    encode = FeatureHasher(n_features=65536, input_type="dict", dtype="float32").transform
    blocks, counts, digest = prepare_blocks(samples * 2, encode, batch_size=6)
    _, *targets = blocks[0]
    for arm in ARMS:
        outputs = tuple(torch.zeros(shape, requires_grad=True) for shape in
                        ((6,), (6, 70), (6, 5), (6, 5), (6,)))
        value, kept = training_loss(outputs, *targets, ARMS[arm])
        assert torch.isfinite(value)
        assert kept.item() == (2 if arm == "B6" else 4)
        if arm == "B0":
            torch.testing.assert_close(value, none_heads.loss(outputs, *targets))
        value.backward()
        for head in outputs[1:4]:
            assert not head.grad[2:].count_nonzero()
        if arm == "B1":
            assert outputs[0].grad[2:].count_nonzero() == 4
            assert outputs[4].grad[2:].count_nonzero() == 4
        if arm == "B6":
            assert outputs[0].grad[2:4].count_nonzero() == 2
            assert not outputs[0].grad[4:].count_nonzero()
            ranked = tuple(x.detach().clone().requires_grad_() for x in outputs)
            with torch.no_grad():
                ranked[0][2:] = torch.tensor([-2., 3., 1., 4.])
            training_loss(ranked, *targets, ARMS[arm])[0].backward()
            assert ranked[0].grad[[3, 5]].count_nonzero() == 2
            assert not ranked[0].grad[[2, 4]].count_nonzero()
        for label in (-1, 0):
            empty_split = [torch.full((6,), label), torch.zeros(6, dtype=torch.long),
                           torch.zeros(6, dtype=torch.long), torch.zeros(6)]
            assert torch.isfinite(training_loss(outputs, *empty_split, ARMS[arm])[0])
    metadata = {"types": [str(i) for i in range(70)], "train": "synthetic",
                "blocks_sha256": digest}
    order_hashes = set()
    for arm in ARMS:
        checkpoint = fit(blocks, counts, metadata, arm, epochs=2)
        order_hashes.add(checkpoint["training"]["order_sha256"])
        model = ProjectedHeads() if arm == "B7" else none_heads.HeadModel()
        model.load_state_dict(checkpoint["heads"])
        assert all(torch.isfinite(x).all() for x in model(blocks[0][0]))
        if arm in ("B3", "B7"):
            buffer = io.BytesIO()
            torch.save(checkpoint, buffer)
            buffer.seek(0)
            restored, saved = load_checkpoint(buffer)
            assert saved["train"] == "synthetic"
            for expected, actual in zip(model(blocks[0][0]), restored(blocks[0][0]), strict=True):
                torch.testing.assert_close(actual, expected)
    assert len(order_hashes) == 1
    print("Synthetic B0-B7 checks passed; no training/evaluation files accessed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, choices=(2, 3), default=3)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS)[:7])
    parser.add_argument("--b7", action="store_true", help="Include nonlinear B7 versus B3")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.batch_size <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("batch-size and lr must be positive")
    arms = set(args.arms) | ({"B7"} if args.b7 else set())
    # Always materialize the explicitly matched comparator for mining/projection.
    if arms & {"B6", "B7"}:
        arms.add("B3")
    arms = [arm for arm in ARMS if arm in arms]
    for arm in arms:
        path = args.output / arm / "model.pt"
        if path.exists():
            raise FileExistsError(path)
    torch.set_num_threads(1)
    # Lazy import: none_run initializes its inventory from the training labels.
    import none_run as n

    s = n.s
    original = s.load(n.BASE).metadata["inputs"]["train"]
    docs = s.Documents(s.STRICT, n.LABELS, n.ALL, size=80000, expected=81959)
    if docs.manifest != original:
        raise ValueError("Different source or sample from the original 80k training set")
    foundation = s.Foundation()
    blocks, counts, digest = prepare_blocks(
        n.training_batches(docs, foundation), n.matrix, args.batch_size
    )
    if counts["exact"] != 197964 or not counts["negative"]:
        raise ValueError(f"Unexpected original training sample counts: {counts}")
    metadata = {
        "types": n.TYPES, "train": original["selected_sha256"],
        "train_manifest": original, "source_checkpoint_sha256": s.file_hash(n.BASE),
        "trainer_sha256": s.file_hash(Path(__file__)),
        "blocks_sha256": digest, "batch_size": args.batch_size,
        "sample_api": "none_run.training_batches/none_targets.samples",
        "block_layout": "stable positive rows then stable negative rows",
        "comparisons": {a: b for a, b in COMPARISONS.items() if a in arms and b in arms},
    }
    print(json.dumps({"arms": arms, "counts": counts, "train": metadata["train"]}), flush=True)
    for arm in arms:
        checkpoint = fit(blocks, counts, metadata, arm, args.device, args.epochs,
                         args.seed, args.lr)
        path = args.output / arm / "model.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
        path.with_name("training.json").write_text(json.dumps({
            "arm": arm, "config": checkpoint["config"], "counts": counts,
            "training": checkpoint["training"], "loss": checkpoint["loss"],
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
