"""Matched from-scratch width transfer; only requires packed synthetic tensors."""

import argparse
import hashlib
import math
import random
import time
from pathlib import Path

import mup
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

RATES = (0.0005, 0.0015, 0.0045)
SEED = 42
TRAIN_SHA = "e386a527d8b89764cb49f68111fb5c4ec5571154277503c4d3035dfa09a6fedb"


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 3), nn.GELU(), nn.Linear(width * 3, width)
        )
        self.before = nn.LayerNorm(width)
        self.after = nn.LayerNorm(width)

    def forward(self, x, mask):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.before(x))
            .view(b, t, 3, d // 32, 32)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        # Fixed head dimension across widths; only the number of heads changes.
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.output(z.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.after(x))


class Micro(nn.Module):
    def __init__(self, width, scaled):
        super().__init__()
        self.word = nn.Embedding(8192, 8, padding_idx=0)
        self.input = nn.Linear(24 * 8, width)
        self.rule = nn.Linear(630, width, bias=False)
        self.gate = nn.Linear(width, width)
        self.pos = nn.Embedding(512, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(4))
        self.norm = nn.LayerNorm(width)
        head = mup.MuReadout if scaled else nn.Linear
        self.tags = head(width, 141)
        self.point = head(width, 64, bias=False)

    def forward(self, ids, hints, mask):
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.input(self.word(ids).flatten(2)) + 0.2 * self.pos(pos)
        x = x + torch.sigmoid(self.gate(x)) * self.rule(hints) * 8
        for layer in self.blocks:
            x = layer(x, mask)
        h = self.norm(x)
        q, k = self.point(h).chunk(2, -1)
        pointers = (q @ k.transpose(1, 2)) / math.sqrt(32)
        return self.tags(h), pointers.masked_fill(~mask[:, None, :], -1e4)


def build(width, scaled, device="cpu"):
    torch.manual_seed(SEED)
    model = Micro(width, scaled).to(device)
    if scaled:
        mup.set_base_shapes(model, Micro(128, True), delta=Micro(256, True))
    return model


def batches(data, device):
    lengths = data["lengths"].tolist()
    columns = [torch.split(t, lengths) for t in data["features"]]
    for i in range(0, len(lengths), 64):
        ids, bits, y, ptr = [
            pad_sequence(
                col[i : i + 64], batch_first=True, padding_value=0 if j < 2 else -100
            ).to(device)
            for j, col in enumerate(columns)
        ]
        hints = (
            (bits.unsqueeze(-1) >> torch.arange(8, device=device, dtype=torch.uint8))
            & 1
        ).flatten(2)[:, :, :630]
        mask = torch.arange(ids.size(1), device=device)[None, :] < data["lengths"][
            i : i + 64, None
        ].to(device)
        yield ids.long(), hints, mask, y.long(), ptr.long()


def fit(width, scaled, lr, blocks, device, epochs=4):
    model = build(width, scaled, device)
    factory = mup.MuAdamW if scaled else torch.optim.AdamW
    optimizer = factory(model.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    start = time.monotonic()
    history = []
    for epoch in range(epochs):
        order = list(range(len(blocks)))
        rng.shuffle(order)
        total = 0
        for i in order:
            ids, hints, mask, y, ptr = blocks[i]
            optimizer.zero_grad(set_to_none=True)
            enabled = torch.rand((len(ids), 1, 1), device=device) > 0.15
            scores, points = model(ids, (hints * enabled).float(), mask)
            loss = F.cross_entropy(scores.flatten(0, 1), y.flatten())
            aux = F.cross_entropy(
                points.flatten(0, 1), ptr.flatten(), reduction="sum"
            ) / (ptr >= 0).sum().clamp_min(1)
            joint = loss + 0.1 * aux
            joint.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += joint.detach()
        history.append(float(total) / len(order))
        if not math.isfinite(history[-1]):
            raise ValueError("Nonfinite training loss")
        print(width, scaled, lr, epoch + 1, history[-1], flush=True)
    return {
        "state": model.cpu().state_dict(),
        "width": width,
        "scaled": scaled,
        "lr": lr,
        "groups": [g["lr"] for g in optimizer.param_groups],
        "losses": history,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": time.monotonic() - start,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, choices=(128, 256), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if hashlib.sha256(args.data.read_bytes()).hexdigest() != TRAIN_SHA:
        raise ValueError("Unexpected input")
    data = torch.load(args.data, weights_only=True, map_location="cpu")
    torch.set_num_threads(2)
    blocks = list(batches(data, "cuda"))
    gpu = torch.cuda.get_device_name()
    print(gpu, len(blocks), flush=True)
    trained = [
        fit(args.width, scaled, lr, blocks, "cuda")
        for scaled in ([True] if args.width == 128 else [True, False])
        for lr in RATES
    ]
    torch.save(
        {
            "train": TRAIN_SHA,
            "gpu": gpu,
            "steps": len(blocks) * 4,
            "version": str(torch.__version__),
            "models": trained,
        },
        args.out,
    )


if __name__ == "__main__":
    main()
