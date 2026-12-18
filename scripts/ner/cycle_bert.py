"""Standalone train-only BIO tagger. Requires torch>=2.3 and transformers with safetensors.

Spans use half-open Python character offsets. Predictions are bounded by tokenizer
pieces; flat BIO cannot encode overlapping entities or boundaries inside a piece.
"""

import argparse
import hashlib
import json
import random
import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from itertools import islice
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

MODELS = {
    "tiny2": ("cointegrated/rubert-tiny2", "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"),
    "large": (
        "distilbert/distilbert-base-multilingual-cased",
        "45c032ab32cc946ad88a166f7cb282f58c753c2e",
    ),
}
LABEL_COUNTS = (51, 70)
IGNORE = -100
Span = tuple[int, int, str]


def _artifact_dir(out, labels, model):
    if labels not in LABEL_COUNTS or model not in MODELS:
        raise ValueError(f"Unsupported model/label combination: {model}/{labels}")
    return out / f"{model}-{labels}"


def _options(model):
    repo, revision = MODELS[model]
    return repo, {"revision": revision, "trust_remote_code": False, "token": False}


def _tokenizer(model):
    repo, options = _options(model)
    tokenizer = AutoTokenizer.from_pretrained(repo, use_fast=True, **options)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for character offsets")
    return tokenizer


def _tag_maps(names):
    tags = ["O", *(f"{prefix}-{name}" for name in names for prefix in ("B", "I"))]
    return {"id2label": dict(enumerate(tags)), "label2id": {tag: i for i, tag in enumerate(tags)}}


def _pieces(text, tokenizer):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)
    ids, offsets = [], []
    for token, (start, end) in zip(encoded.input_ids, encoded.offset_mapping, strict=True):
        if start < end:
            ids.append(token)
            offsets.append((start, end))
    return ids, offsets


def _targets(text, offsets, entities, begins):
    tags = [0] * len(offsets)
    starts = [start for start, _ in offsets]
    ends = [end for _, end in offsets]
    spans = []
    for entity in entities:
        begin = begins.get(entity["type"])
        if begin is None:
            continue
        start, end = entity["start"], entity["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError(f"Invalid entity offsets: [{start}, {end})")
        spans.append((start, -end, begin))
    # When annotations share pieces, keep the earliest start, then the longest span.
    for start, neg_end, begin in sorted(spans):
        first, stop = bisect_right(ends, start), bisect_left(starts, -neg_end)
        if first < stop and not any(tags[first:stop]):
            tags[first:stop] = [begin] + [begin + 1] * (stop - first - 1)
    return tags


def _windows(ids, tokenizer, max_length, tags=None):
    # Both pinned encoders have exactly two single-sequence special tokens.
    budget = max_length - 2
    for start in range(0, len(ids), budget):
        end = start + budget
        yield ([tokenizer.cls_token_id, *ids[start:end], tokenizer.sep_token_id],
               None if tags is None else [IGNORE, *tags[start:end], IGNORE])


def _batch(windows, pad_id, max_length, device):
    width = max(len(ids) for ids, _ in windows)
    if device.type == "cuda":
        width = min(max_length, (width + 7) // 8 * 8)
    ids_rows, masks, targets = [], [], []
    for ids, tags in windows:
        pad = width - len(ids)
        ids_rows.append(ids + [pad_id] * pad)
        masks.append([1] * len(ids) + [0] * pad)
        if tags is not None:
            targets.append(tags + [IGNORE] * pad)
    batch = {"input_ids": torch.tensor(ids_rows), "attention_mask": torch.tensor(masks)}
    if targets:
        batch["labels"] = torch.tensor(targets)
    return {key: value.to(device) for key, value in batch.items()}


def _batch_indices(windows, size, rng):
    indices = list(range(len(windows)))
    rng.shuffle(indices)
    # Bucket within shuffled pools, then shuffle the batches to mix lengths over an epoch.
    pool_size = size * 32
    for start in range(0, len(indices), pool_size):
        indices[start:start + pool_size] = sorted(
            indices[start:start + pool_size], key=lambda i: len(windows[i][0])
        )
    batches = [indices[start:start + size] for start in range(0, len(indices), size)]
    rng.shuffle(batches)
    return batches


def _decode(offsets, tags, names):
    spans = set()
    active = None
    for (start, end), tag in zip(offsets, tags, strict=True):
        name = names[(tag - 1) // 2] if tag else None
        if tag and tag % 2 == 0 and active is not None and active[2] == name:
            active = (active[0], end, name)
        else:
            if active is not None:
                spans.add(active)
            # Repair an I without a matching active span as a new entity.
            active = (start, end, name) if tag else None
    if active is not None:
        spans.add(active)
    return spans


def load(out: Path, labels: int, model: str) -> Callable[[str], set[Span]]:
    """Load the selected artifact from the CLI's output root and return a CPU predictor."""
    root = _artifact_dir(out, labels, model)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    repo, options = _options(model)
    names = metadata["labels"]
    if (metadata["format_version"], metadata["model"], metadata["repo"], metadata["revision"],
            len(names)) != (1, model, repo, options["revision"], labels):
        raise ValueError(f"Artifact metadata does not match {model}/{labels}: {root}")
    max_length = metadata["max_length"]
    tokenizer = _tokenizer(model)
    config = AutoConfig.from_pretrained(repo, **options, **_tag_maps(names))
    with torch.device("cpu"):
        encoder = AutoModelForTokenClassification.from_config(config)
    encoder.load_state_dict(torch.load(root / "weights.pt", map_location="cpu",
                                       weights_only=True, mmap=True))
    encoder.eval()
    device = torch.device("cpu")

    @torch.inference_mode()
    def predict(text: str) -> set[Span]:
        ids, offsets = _pieces(text, tokenizer)
        windows = _windows(ids, tokenizer, max_length)
        tags = []
        while batch := list(islice(windows, 8)):
            logits = encoder(**_batch(batch, tokenizer.pad_token_id, max_length, device)).logits
            predictions = logits.argmax(dim=-1).tolist()
            for (window_ids, _), row in zip(batch, predictions, strict=True):
                tags.extend(row[1:len(window_ids) - 1])
        return _decode(offsets, tags, names)

    return predict


def train(args):
    started = time.monotonic()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu or a CUDA-enabled runtime")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    label_map = json.loads((args.data / "labels.json").read_text(encoding="utf-8"))
    names = [label_map[str(i)] for i in range(1, args.labels + 1)]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Selected labels must be unique non-empty type names")
    begins = {name: 2 * i + 1 for i, name in enumerate(names)}
    tokenizer = _tokenizer(args.model)
    windows = []
    rows = 0
    with (args.data / "train.jsonl").open(encoding="utf-8") as source:
        for line_no, line in islice(((i, line) for i, line in enumerate(source, 1) if line.strip()),
                                    args.limit):
            try:
                row = json.loads(line)
                text = row["text"]
                ids, offsets = _pieces(text, tokenizer)
                tags = _targets(text, offsets, row["entities"], begins)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"train.jsonl:{line_no}: {exc}") from exc
            windows.extend(_windows(ids, tokenizer, args.max_length, tags))
            rows += 1
    if not windows:
        raise ValueError("No tokenizable training text in train.jsonl")

    repo, options = _options(args.model)
    scratch = getattr(args, 'scratch', False)
    if scratch:
        if getattr(args, 'initial', None):
            raise ValueError('Cannot combine random initialization with a checkpoint')
        config = AutoConfig.from_pretrained(repo, **options, **_tag_maps(names))
        encoder = AutoModelForTokenClassification.from_config(config)
    else:
        encoder = AutoModelForTokenClassification.from_pretrained(
            repo, use_safetensors=True, **options, **_tag_maps(names)
        )
    encoder = encoder.to(device).train()
    if getattr(args, 'initial', None):
        source = args.initial
        previous = json.loads((source / 'metadata.json').read_text())
        if previous['labels'] != names or previous['revision'] != options['revision']:
            raise ValueError('Incompatible initial checkpoint')
        encoder.load_state_dict(torch.load(source/'weights.pt', weights_only=True, map_location='cpu'))
    cuda = device.type == "cuda"
    amp_dtype = torch.float32
    if cuda:
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, fused=cuda)
    batch_size = args.batch_size or (8 if args.model == "large" else 16)
    print(f"{rows} rows, {len(windows)} windows, batch={batch_size}, {device}, {amp_dtype}", flush=True)
    updates = 0
    for epoch in range(args.epochs):
        total_loss = torch.zeros((), device=device)
        batches = _batch_indices(windows, batch_size, rng)
        for indices in batches:
            batch = _batch([windows[i] for i in indices], tokenizer.pad_token_id,
                           args.max_length, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=cuda):
                loss = encoder(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += int(scaler.get_scale() >= scale)
            total_loss += loss.detach()
        print(f"epoch {epoch + 1}/{args.epochs} loss={total_loss.item() / len(batches):.5f}", flush=True)

    optimizer.zero_grad(set_to_none=True)
    del optimizer
    root = _artifact_dir(args.out, args.labels, args.model)
    root.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.cpu().state_dict(), root / "weights.pt")
    metadata = {"format_version": 1, "model": args.model, "repo": repo, "revision": options["revision"],
                "labels": names, "max_length": args.max_length}
    metadata.update(scratch=scratch, rows=rows, epochs=args.epochs, seed=args.seed, batch_size=batch_size, updates=updates, windows=len(windows), lr=args.lr,
                    device=torch.cuda.get_device_name() if cuda else 'cpu', seconds=time.monotonic()-started,
                    train_sha256=hashlib.sha256((args.data/'train.jsonl').read_bytes()).hexdigest())
    (root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    print(f"Saved {root / 'weights.pt'} and {root / 'metadata.json'}", flush=True)


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory with train.jsonl and labels.json")
    parser.add_argument("--out", type=Path, required=True, help="artifact root, also passed to load()")
    parser.add_argument("--labels", type=int, choices=LABEL_COUNTS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--epochs", type=_positive_int, default=2)
    parser.add_argument("--limit", type=_positive_int, help="read only the first N non-blank training rows")
    parser.add_argument("--batch-size", type=_positive_int, help="windows per batch (tiny2: 16, large: 8)")
    parser.add_argument("--max-length", type=_positive_int, default=256, help="tokens per window, including specials")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument('--scratch', action='store_true', help='Use pretrained tokenizer and config but random encoder weights')
    args = parser.parse_args()
    if args.scratch and _artifact_dir(args.out,args.labels,args.model).exists():
        parser.error('Use a new --out for the scratch comparison')
    if not 3 <= args.max_length <= 512:
        parser.error("--max-length must be between 3 and 512")
    if not 0 < args.lr < float("inf"):
        parser.error("--lr must be positive and finite")
    train(args)


if __name__ == "__main__":
    main()
