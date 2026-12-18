"""Fine-tune a RuBERT Tiny2 NER teacher and export regex-token logits."""
import argparse
import json
import math
import os
import platform
import random
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

if __package__:
    from .corpus import LABELS
else:
    from corpus import LABELS


MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
TOKEN_RE = re.compile(r"\w+|[^\w\s]")
BIO = ("O", *(f"{prefix}-{label}" for label in LABELS for prefix in ("B", "I")))
BEGIN = {label: 1 + 2 * i for i, label in enumerate(LABELS)}
IGNORE = -100
SPLITS = ("train", "dev", "transfer")


@dataclass
class Window:
    ids: list[int]
    first: list[int]
    targets: list[int] | None = None


def load_teacher(device):
    options = {"revision": REVISION, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True, **options)
    if not tokenizer.is_fast:
        raise RuntimeError("RuBERT Tiny2 requires a fast tokenizer for word IDs")
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL, use_safetensors=True, num_labels=len(BIO),
        id2label=dict(enumerate(BIO)), label2id={tag: i for i, tag in enumerate(BIO)},
        **options,
    ).to(device=device, dtype=torch.float32)
    return tokenizer, model


def bio_targets(tokens, entities, text_length):
    starts = [token.start() for token in tokens]
    ends = [token.end() for token in tokens]
    targets = [0] * len(tokens)
    for entity in entities:
        start, end = entity["start"], entity["end"]
        if not 0 <= start < end <= text_length:
            raise ValueError(f"Invalid entity offsets: [{start}, {end})")
        first, stop = bisect_right(ends, start), bisect_left(starts, end)
        if first >= stop:
            raise ValueError(f"Entity [{start}, {end}) does not intersect a regex token")
        if any(targets[first:stop]):
            raise ValueError(f"Entity [{start}, {end}) shares a regex token with another entity")
        begin = BEGIN[entity["type"]]
        targets[first:stop] = [begin] + [begin + 1] * (stop - first - 1)
    return targets


def encode(text, tokenizer, max_length, entities=None):
    tokens = list(TOKEN_RE.finditer(text))
    tags = None if entities is None else bio_targets(tokens, entities, len(text))
    if not tokens:
        return []
    encoded = tokenizer([t.group() for t in tokens], is_split_into_words=True,
                        add_special_tokens=False, truncation=False, verbose=False)
    pieces = [[] for _ in tokens]
    for piece_id, word in zip(encoded["input_ids"], encoded.word_ids(), strict=True):
        pieces[word].append(piece_id)

    # BERT windows use [CLS] and [SEP]. Supervise only the first piece per regex token.
    budget = max_length - 2
    windows = []
    window = Window([tokenizer.cls_token_id], [], None if tags is None else [IGNORE])
    for i, word_pieces in enumerate(pieces):
        # Normalization can drop isolated characters; preserve their regex row via [UNK].
        ids = (word_pieces or [tokenizer.unk_token_id])[:budget]
        if len(window.ids) + len(ids) + 1 > max_length:
            window.ids.append(tokenizer.sep_token_id)
            if window.targets is not None:
                window.targets.append(IGNORE)
            windows.append(window)
            window = Window([tokenizer.cls_token_id], [], None if tags is None else [IGNORE])
        window.first.append(len(window.ids))
        window.ids.extend(ids)
        if window.targets is not None:
            window.targets.extend([tags[i]] + [IGNORE] * (len(ids) - 1))
    window.ids.append(tokenizer.sep_token_id)
    if window.targets is not None:
        window.targets.append(IGNORE)
    windows.append(window)
    return windows


def collate(windows, pad_id, device, training=False):
    lengths = [len(window.ids) for window in windows]
    width = max(lengths)
    inputs = {
        "input_ids": torch.tensor([w.ids + [pad_id] * (width - n)
                                   for w, n in zip(windows, lengths)], device=device),
        "attention_mask": torch.tensor([[1] * n + [0] * (width - n) for n in lengths],
                                       device=device),
    }
    if training:
        inputs["labels"] = torch.tensor([w.targets + [IGNORE] * (width - n)
                                         for w, n in zip(windows, lengths)], device=device)
    return inputs


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def train(model, windows, tokenizer, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    model.train()
    for epoch in range(args.epochs):
        rng.shuffle(windows)
        total_loss = count = 0
        for batch in batches(windows, args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = model(**collate(batch, tokenizer.pad_token_id, device, training=True)).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            tokens = sum(len(w.first) for w in batch)
            total_loss += loss.item() * tokens
            count += tokens
        print(f"epoch {epoch + 1}/{args.epochs}: token loss {total_loss / count:.5f}", flush=True)


@torch.inference_mode()
def predict(model, texts, tokenizer, max_length, batch_size, device):
    windows = [(i, w) for i, text in enumerate(texts) for w in encode(text, tokenizer, max_length)]
    parts = defaultdict(list)
    for batch in batches(windows, batch_size):
        logits = model(**collate([w for _, w in batch], tokenizer.pad_token_id, device)).logits
        logits = logits.to(device="cpu", dtype=torch.float32)
        for scores, (i, window) in zip(logits, batch, strict=True):
            parts[i].append(scores[window.first])
    return [torch.cat(parts[i], dim=0) if i in parts else torch.empty((0, len(BIO)), dtype=torch.float32)
            for i in range(len(texts))]


def benchmark(model, texts, tokenizer, max_length, device):
    texts = texts[:64]
    stats = {"split": "dev", "documents": len(texts), "requested_documents": 64,
             "batch_size": 1, "threads": torch.get_num_threads(),
             "scope": "regex and WordPiece preprocessing, forward, CPU logits projection"}
    if not texts:
        return {**stats, "status": "skipped: dev is empty"}
    for text in texts[:5]:
        predict(model, [text], tokenizer, max_length, 1, device)
    times = []
    for text in texts:
        started = perf_counter()
        predict(model, [text], tokenizer, max_length, 1, device)
        times.append((perf_counter() - started) * 1000)
    return {**stats, "warmup_documents": min(5, len(texts)), "p50_ms": median(times),
            "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1]}


def read_split(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512, help="WordPieces per window including specials")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.max_length < 3 or not 0 < args.lr < math.inf:
        parser.error("Require positive epochs, batch size and learning rate, and max length >= 3")
    device = torch.device(args.device)
    if device.type == "cpu":
        # Also disable the tokenizer's native thread pool for the latency measurement.
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    started_at = datetime.now(UTC).isoformat()
    started = perf_counter()
    rows = {split: read_split(args.data / f"{split}.jsonl") for split in SPLITS}
    tokenizer, model = load_teacher(device)
    if args.max_length > model.config.max_position_embeddings:
        parser.error(f"Max length exceeds {model.config.max_position_embeddings} model positions")
    windows = []
    for i, row in enumerate(rows["train"]):
        try:
            windows.extend(encode(row["text"], tokenizer, args.max_length, row["entities"]))
        except (ValueError, KeyError) as exc:
            raise ValueError(f"train.jsonl row {i + 1}: {exc}") from exc
    if not windows:
        parser.error("train.jsonl has no regex tokens to supervise")
    train_started = perf_counter()
    train(model, windows, tokenizer, args, device)
    train_seconds = perf_counter() - train_started
    model.eval()

    texts = {split: [row["text"] for row in rows[split]] for split in SPLITS}
    logits = {split: [scores for batch in batches(split_texts, args.batch_size)
                      for scores in predict(model, batch, tokenizer, args.max_length, args.batch_size, device)]
              for split, split_texts in texts.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "checkpoint"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    torch.save(logits, args.out / "logits.pt")
    torch.set_num_threads(1)
    cpu_benchmark = benchmark(model.cpu(), texts['dev'], tokenizer, args.max_length, torch.device('cpu'))
    metadata = {
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "elapsed_seconds": perf_counter() - started,
        "training_seconds": train_seconds,
        "base_checkpoint": {"repo_id": MODEL, "revision": REVISION, "format": "safetensors"},
        "checkpoint": "checkpoint/model.safetensors",
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "machine": platform.machine(), "device": str(device),
                        "torch_intraop_threads": torch.get_num_threads(),
                        "torch_interop_threads": torch.get_num_interop_threads(),
                        "packages": {name: version(name) for name in
                                     ("torch", "transformers", "safetensors", "tokenizers", "huggingface_hub")}},
        "parameters": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "splits": {split: len(items) for split, items in logits.items()},
        "logits": {"path": "logits.pt", "dtype": "float32", "token_pattern": TOKEN_RE.pattern,
                   "projection": "first WordPiece", "id_to_label": BIO},
        "cpu_benchmark": cpu_benchmark,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(f"Wrote {args.out / 'logits.pt'} and metadata", flush=True)


if __name__ == "__main__":
    main()
