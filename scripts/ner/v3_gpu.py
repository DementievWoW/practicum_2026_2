"""Character TCN for all 51 labels, matched clean/noisy training budgets."""

import hashlib
import json
import random
import time
from pathlib import Path

import torch
from lex51_ocr import corrupt
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

SEEDS = (42, 137, 431)


def features(text):
    return torch.tensor(
        [
            [
                1 + ord(c) % 4095,
                1 + c.isupper() + 2 * c.isdigit() + 4 * c.isalpha() + 8 * c.isspace(),
                1 + (0x400 <= ord(c) <= 0x52F) + 2 * c.isascii(),
            ]
            for c in text
        ]
    )


class CharNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.ch = nn.Embedding(4096, 48, padding_idx=0)
        self.shape = nn.Embedding(32, 8, padding_idx=0)
        self.script = nn.Embedding(8, 8, padding_idx=0)
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(64, 128, 3, dilation=d, padding=d),
                nn.GLU(1),
                nn.Dropout(0.12),
            )
            for d in (1, 2, 4, 8, 16, 32, 1)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(64) for _ in self.layers)
        self.head = nn.Linear(64, 103)

    def forward(self, x):
        mask = x[:, :, :1].ne(0)
        h = torch.cat(
            (self.ch(x[:, :, 0]), self.shape(x[:, :, 1]), self.script(x[:, :, 2])), 2
        )
        for layer, norm in zip(self.layers, self.norms, strict=True):
            h = norm(h + layer(h.transpose(1, 2)).transpose(1, 2)) * mask
        return self.head(h)


def prepare(rows, labels):
    xs, ys = [], []
    for r in rows:
        xs.append(features(r["text"]))
        y = torch.zeros(len(r["text"]), dtype=torch.long)
        for e in r["entities"]:
            a, b = e["start"], e["end"]
            tag = 1 + 2 * labels.index(e["type"])
            y[a], y[a + 1 : b] = tag, tag + 1
        ys.append(y)
    return pad_sequence(xs, batch_first=True), pad_sequence(
        ys, batch_first=True, padding_value=-100
    )


def load(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = CharNet().eval()
    model.load_state_dict(saved.pop("state"))

    @torch.inference_mode()
    def predict(text):
        if not text:
            return set()
        from tcn import spans

        tags = model(features(text)[None])[0].argmax(-1).tolist()
        return {(a, b, saved["labels"][k]) for a, b, k in spans(tags)}

    return predict, saved


def main():
    data = Path("train.jsonl").read_bytes()
    rows = list(map(json.loads, data.splitlines()))
    replace = set(random.Random(15).sample(range(len(rows)), len(rows) // 2))
    labels = sorted({e["type"] for r in rows for e in r["entities"]})
    assert len(labels) == 51
    noisy = corrupt(rows)
    torch.set_float32_matmul_precision("high")
    for mode in ("clean", "mixed"):
        source = (
            rows
            if mode == "clean"
            else [
                n if i in replace else r
                for i, (r, n) in enumerate(zip(rows, noisy, strict=True))
            ]
        )
        x, y = (v.cuda() for v in prepare(source, labels))
        for seed in SEEDS:
            torch.manual_seed(seed)
            net = CharNet().cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
            losses = []
            start = time.perf_counter()
            for epoch in range(6):
                loss_sum = 0
                batches = torch.randperm(len(source), device="cuda").split(128)
                for ids in batches:
                    opt.zero_grad(set_to_none=True)
                    z = net(x[ids])
                    loss = F.cross_entropy(z.flatten(0, 1), y[ids].flatten())
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    loss_sum += loss.detach()
                losses.append(float(loss_sum) / len(batches))
                print(mode, seed, epoch + 1, round(losses[-1], 5), flush=True)
            torch.save(
                {
                    "state": net.cpu().state_dict(),
                    "labels": labels,
                    "seed": seed,
                    "mode": mode,
                    "train_sha256": hashlib.sha256(data).hexdigest(),
                    "losses": losses,
                    "device": torch.cuda.get_device_name(),
                    "torch": str(torch.__version__),
                    "elapsed": time.perf_counter() - start,
                },
                f"{mode}-{seed}.pt",
            )


if __name__ == "__main__":
    main()
