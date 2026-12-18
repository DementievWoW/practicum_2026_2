"""Full C200 tensor preparation and training. Only synthetic tensors leave the host."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

OUT = Path("experiments/ner/ml_scraber/micro-full")
LR = 0.0005
COUNT = 210200


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    import numpy as np
    import paired_v3_train as paired
    from micro_prepare import pointer_targets

    torch.set_num_threads(1)
    source = paired.C200 / "train.jsonl"
    if sha(source) != paired.TRAIN_SHA:
        raise ValueError("C200 digest mismatch")
    labels = json.loads((paired.C200 / "manifest.json").read_text())["labels"]
    if len(set(labels)) != 70:
        raise ValueError("Expected 70 labels")
    OUT.mkdir(exist_ok=True)
    dest = OUT / "train.pt"
    if dest.exists():
        raise FileExistsError(dest)
    lengths = []
    chunks = []
    expanded = 0
    # Keep one large set of arrays rather than four small torch objects per document.
    with source.open() as f:
        for line in f:
            row = json.loads(line)
            v = paired.item(row, labels)
            if not 0 < len(v["ids"]) <= 512:
                raise ValueError("Unsupported length")
            lengths.append(len(v["ids"]))
            expanded += v["expanded"]
            chunks.append(
                (
                    v["ids"].numpy().astype("int16"),
                    np.packbits(v["evidence"].numpy(), axis=1, bitorder="little"),
                    v["y"].numpy().astype("int16"),
                    pointer_targets(row, v["offsets"]).numpy(),
                )
            )
            if len(lengths) % 50000 == 0:
                print("encoded", len(lengths), flush=True)
    assert len(lengths) == COUNT
    order = np.random.default_rng(42).permutation(COUNT)
    order = order[np.argsort(np.asarray(lengths)[order], kind="stable")]
    features = [
        torch.from_numpy(np.concatenate([chunks[i][k] for i in order]))
        for k in range(4)
    ]
    lens = torch.tensor(np.asarray(lengths)[order])
    torch.save({"features": features, "lengths": lens}, dest)
    manifest = {
        "sha256": sha(dest),
        "source": paired.TRAIN_SHA,
        "rows": COUNT,
        "tokens": sum(lengths),
        "max_tokens": max(lengths),
        "expanded": expanded,
        "labels": labels,
        "weak_pointers": int((features[3] >= 0).sum()),
        "ignored": int((features[2] == -100).sum()),
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print({k: v for k, v in manifest.items() if k != "labels"})


class DeviceBatches:
    def __init__(self, blocks, device):
        self.blocks = blocks
        self.device = device

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        return tuple(v.to(self.device) for v in self.blocks[index])


def train(path, width, expected, dest=Path("result.pt")):
    import micro_train as pilot

    if sha(path) != expected:
        raise ValueError("Unexpected data")
    torch.set_num_threads(2)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if len(data["lengths"]) != COUNT or data["lengths"].max() > 512:
        raise ValueError("Incomplete training data")
    blocks = DeviceBatches(list(pilot.batches(data, "cpu")), "cuda")
    print("training", width, len(blocks), torch.cuda.get_device_name(), flush=True)
    spec = pilot.fit(width, True, LR, blocks, "cuda")
    torch.save(
        {
            "spec": spec,
            "train": expected,
            "steps": 4 * len(blocks),
            "rows": COUNT,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
        },
        dest,
    )


def local():
    from colab_disputes_train import checkpoint_sha, publish

    manifest = json.loads((OUT / "manifest.json").read_text())
    for width in (128, 256):
        dest = OUT / f"w{width}.pt"
        if dest.exists():
            checkpoint_sha(dest)
            continue
        tmp = dest.with_suffix(".partial")
        train(OUT / "train.pt", width, manifest["sha256"], tmp)
        publish(tmp, dest, sha(tmp))
        print(width, checkpoint_sha(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, choices=(128, 256, 384, 512))
    p.add_argument("--digest")
    p.add_argument("--local", action="store_true")
    args = p.parse_args()
    if args.local:
        local()
    elif args.width:
        train(Path("train.pt"), args.width, args.digest)
    else:
        prepare()
