"""Synthetic-only TCN smoke test. Run from the project root."""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import torch
from torch import nn

LABELS = (
    "ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО", "ДАТА_РОЖДЕНИЯ", "МЕСТО_РОЖДЕНИЯ",
    "ГОРОД", "УЛИЦА", "ДОМ_КВАРТИРА", "СТРАНА", "МЕСТОПОЛОЖЕНИЕ",
    "ПАСПОРТ_КЕМ_ВЫДАН", "ОРГАНИЗАЦИЯ", "ОТРАСЛЬ", "ДОЛЖНОСТЬ", "ЗАРПЛАТА",
)
FIELDS = (
    "фамилия", "имя", "отчество", "родился", "место рождения", "город",
    "улица", "дом", "страна", "местоположение", "выдавший орган",
    "организация", "отрасль", "должность", "зарплата",
)
TEMPLATES = {"train": "Карточка: {} = {}.", "dev": "Письмо — {} указан как {}.",
             "test": "Журнал | {} | {} |"}


def corpus(split):
    rows = []
    for index in range(32):
        label = index % len(LABELS)
        value = f"Фиктивный-{split}-{index}"
        sentence = TEMPLATES[split].format(FIELDS[label], value)
        start = sentence.index(value)
        end = start + len(value)
        assert sentence[start:end] == value
        rows.append({"id": f"{split}-{index}", "text": sentence,
                     "entities": [{"start": start, "end": end, "type": LABELS[label]}]})
    return rows


def encode(rows, vocab, device):
    width = max(len(row["text"]) for row in rows)
    chars = torch.zeros((len(rows), width), dtype=torch.long)
    tags = torch.full_like(chars, -100)
    for index, row in enumerate(rows):
        sentence = row["text"]
        chars[index, :len(sentence)] = torch.tensor([vocab.get(c, 1) for c in sentence])
        tags[index, :len(sentence)] = 0
        for span in row["entities"]:
            start, end = span["start"], span["end"]
            label = 1 + 2 * LABELS.index(span["type"])
            tags[index, start] = label
            tags[index, start + 1:end] = label + 1
    return chars.to(device), tags.to(device)


class SmokeTCN(nn.Module):
    """Character-only precursor to the planned token-context architecture."""
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 32, padding_idx=0)
        self.local = nn.Conv1d(32, 48, 3, padding=1)
        self.project = nn.Conv1d(48, 96, 5, padding=2)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(96, 96, 3, padding=d, dilation=d, groups=96),
                          nn.GELU(), nn.Conv1d(96, 96, 1))
            for d in (1, 2, 4, 8, 16)
        ])
        self.head = nn.Sequential(nn.Conv1d(144, 64, 1), nn.GELU(), nn.Conv1d(64, 31, 1))

    def forward(self, chars):
        mask = chars.ne(0).unsqueeze(1)
        local = torch.nn.functional.gelu(self.local(self.embedding(chars).transpose(1, 2))) * mask
        context = self.project(local) * mask
        for block in self.blocks:
            context = (context + block(context)) * mask
        return self.head(torch.cat((local, context), dim=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    assert args.steps >= 2
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    splits = {split: corpus(split) for split in TEMPLATES}
    manifest = []
    for split, rows in splits.items():
        artifact = args.out / f"{split}.jsonl"
        artifact.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        manifest.append({"split": split, "family_id": split + "-v1", "source": "synthetic",
                         "generator_version": "smoke-v1", "seed": 42, "documents": len(rows),
                         "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()})
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    vocab = {c: i for i, c in enumerate(sorted(set("".join(r["text"] for r in splits["train"]))), 2)}
    chars, tags = encode(splits["train"], vocab, args.device)
    model = SmokeTCN(len(vocab) + 2).to(args.device)
    initial_weight = model.head[-1].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()
    started = time.perf_counter()
    curve = []
    for _ in range(args.steps):
        optimizer.zero_grad()
        loss = loss_fn(model(chars), tags)
        assert torch.isfinite(loss)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        curve.append(loss.item())
    assert not torch.equal(initial_weight, model.head[-1].weight)
    assert curve[-1] < 0.1 * curve[0]
    checkpoint = args.out / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "vocab": vocab, "step": args.steps, "labels": LABELS}, checkpoint)
    saved = torch.load(checkpoint, map_location=args.device, weights_only=True)
    restored = SmokeTCN(len(vocab) + 2).to(args.device)
    restored.load_state_dict(saved["model"])
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    restored_optimizer.load_state_dict(saved["optimizer"])
    assert int(next(iter(restored_optimizer.state.values()))["step"]) == args.steps
    with torch.no_grad():
        predictions = model(chars)
        torch.testing.assert_close(predictions, restored(chars))
        padded = nn.functional.pad(chars, (0, 8))
        torch.testing.assert_close(predictions, restored(padded)[..., :chars.shape[1]])
        valid = tags.ne(-100)
        accuracy = (predictions.argmax(1)[valid] == tags[valid]).float().mean().item()
    assert accuracy >= 0.98
    metrics = {"steps": args.steps, "seed": 42, "device": args.device, "precision": "fp32",
               "torch": str(torch.__version__), "training_loss": curve, "train_character_accuracy": accuracy,
               "seconds": time.perf_counter() - started, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "peak_cuda_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"loss {curve[0]:.4f} -> {curve[-1]:.4f}, train accuracy {accuracy:.4f}")


if __name__ == "__main__":
    main()
