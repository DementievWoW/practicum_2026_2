"""Train-only, matched 70-class LexTCN pilot with two views per document.

raw = raw/raw, guided = V3/V3, paired = raw/V3. Each update minimizes
the mean of the two token-mean cross entropies, including duplicate controls.
No evaluation files, learned rule models, or pretrained weights are used.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from lex_features import encode
from lex_run import Lex
import pii_rules
import tcn
import v3_fields
import v3_lexicon

ROOT = Path(__file__).resolve().parents[2]
C200 = ROOT / "experiments/ner/ml_scraber/c200"
OUT = ROOT / "experiments/ner/ml_scraber/paired-v1"
TRAIN_SHA = "4142836cb3db509e06a98f04153fed2b0df15611205652a63aedfdbd67b3e43c"
ARMS = {"raw": (False, False), "guided": (True, True), "paired": (False, True)}
SOURCES = ("raw", "field", "lexicon")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def packed(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        h.update(packed([key, str(tensor.dtype), list(tensor.shape)]))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def stratum(row):
    return str(row.get("source", "unknown")), str(row.get("language", "unknown"))


def select(rows, count, seed):
    """Proportional largest-remainder source/language strata; seeded random ranks.

    Neither labels nor rule success affect selection. No coverage oversampling.
    """
    pools = defaultdict(list)
    ids, texts = set(), set()
    for row in rows:
        ident, text = row["id"], row["text"]
        if ident in ids or text in texts:
            raise ValueError("C200 contains duplicate ID or exact text")
        ids.add(ident)
        texts.add(text)
        pools[stratum(row)].append(row)
    total = sum(map(len, pools.values()))
    if not 0 < count <= total:
        raise ValueError("Invalid sample size")
    quotas = {k: count * len(v) // total for k, v in pools.items()}
    ranked = sorted(pools, key=lambda k: (-(count * len(pools[k]) % total), k))
    for key in ranked[:count - sum(quotas.values())]:
        quotas[key] += 1
    result = []
    stats = []
    for key in sorted(pools):
        pool = sorted(pools[key], key=lambda r: digest(packed([seed, r["id"]])))
        result.extend(pool[:quotas[key]])
        stats.append({"source": key[0], "language": key[1],
                      "population": len(pool), "selected": quotas[key]})
    result.sort(key=lambda r: digest(packed([seed, "order", r["id"]])))
    return result, stats


def evidence(text, offsets, labels, sources=SOURCES):
    """Joint source x type x (overlap,start,end) bits, at original offsets.

    Keep competing and unpublished proposals. No rule-selected output or gold
    is substituted for text. Availability is NOT inferred from nonempty evidence.
    """
    if not set(sources) <= set(SOURCES):
        raise ValueError("Unknown evidence source")
    result = torch.zeros(len(offsets), len(SOURCES) * len(labels) * 3, dtype=torch.uint8)
    if not sources:
        return result
    raw = list(pii_rules.scan(text))
    streams = {"raw": raw}
    if "field" in sources:
        streams["field"] = v3_fields.proposals(text, raw)
    if "lexicon" in sources:
        streams["lexicon"] = v3_lexicon.proposals(text, raw)
    index = {name: i for i, name in enumerate(labels)}
    for source in sources:
        for candidate in streams[source]:
            a, b = candidate.start, candidate.end
            if candidate.type not in index:
                continue
            if not 0 <= a < b <= len(text):
                raise ValueError("Rule offsets are not original-text offsets")
            base = (SOURCES.index(source) * len(labels) + index[candidate.type]) * 3
            for i, (left, right) in enumerate(offsets):
                if left < b and a < right:
                    result[i, base] = 1
                    result[i, base + 1] |= int(left <= a < right)
                    result[i, base + 2] |= int(left < b <= right)
    return result


def item(row, labels, *, rules=True):
    offsets, ids, chars = encode(row["text"], 6)
    y = torch.zeros(len(offsets), dtype=torch.long)
    owner = [None] * len(offsets)
    expanded = 0
    for e in sorted(row.get("entities", []), key=lambda e: (e["start"], e["end"])):
        a, b, kind = e["start"], e["end"], e["type"]
        if kind not in labels or not 0 <= a < b <= len(row["text"]):
            raise ValueError("Invalid training gold")
        hits = [i for i, (left, right) in enumerate(offsets) if left < b and a < right]
        if not hits:
            raise ValueError("Gold span contains no lexical token")
        expanded += int((offsets[hits[0]][0], offsets[hits[-1]][1]) != (a, b))
        for j, i in enumerate(hits):
            y[i] = -100 if owner[i] is not None else 1 + labels.index(kind) * 2 + int(j > 0)
            owner[i] = (a, b, kind)
    return {"id": row.get("id"), "text_sha256": digest(row["text"].encode()),
            "gold_sha256": digest(packed(row.get("entities", []))), "offsets": offsets,
            "ids": torch.tensor(ids), "chars": torch.tensor(chars), "y": y,
            "evidence": evidence(row["text"], offsets, labels) if rules else None,
            "expanded": expanded}


def batch(items, views, device):
    ids = pad_sequence([r["ids"] for r in items], batch_first=True).to(device)
    chars = pad_sequence([r["chars"] for r in items], batch_first=True).to(device)
    y = pad_sequence([r["y"] for r in items], batch_first=True, padding_value=-100).to(device)
    hints = pad_sequence([r["evidence"] for r in items], batch_first=True).to(device, torch.float32)
    # View-major layout: same document ID, features and gold at i and B+i.
    available = torch.tensor(views, device=device, dtype=torch.float32).repeat_interleave(len(items))
    return (ids.repeat(2, 1, 1), chars.repeat(2, 1, 1), hints.repeat(2, 1, 1), available), y.repeat(2, 1)


class LexTCN(Lex):
    def __init__(self, labels):
        super().__init__(11)
        self.out = nn.Linear(self.first.out_features, 2 * len(labels) + 1)
        self.rule_projection = nn.Linear(len(SOURCES) * len(labels) * 3 + 1,
                                         self.first.out_features, bias=False)
        nn.init.zeros_(self.rule_projection.weight)

    def forward(self, ids, chars, hints, available):
        mask = ids.ne(0).any(-1, keepdim=True)
        words = chars.flatten(0, 1)
        z = self.cnn(self.char(words).transpose(1, 2)).relu().amax(-1)
        x = self.table(ids).flatten(2)
        x = self.first(torch.cat((x, z.reshape(*ids.shape[:2], -1)), -1))
        available = available[:, None, None].expand(-1, ids.size(1), 1)
        x = (x + self.rule_projection(torch.cat((hints * available, available), -1))) * mask
        for conv, mix in zip(self.convs, self.mix):
            x = (x + mix(F.gelu(conv(x.transpose(1, 2)).transpose(1, 2)))) * mask
        return self.out(x)


def paired_loss(logits, targets):
    left, right = logits.chunk(2)
    y_left, y_right = targets.chunk(2)
    # Flatten to the deterministic 2-D CUDA NLL kernel, not nll_loss2d.
    return (F.cross_entropy(left.flatten(0, 1), y_left.flatten())
            + F.cross_entropy(right.flatten(0, 1), y_right.flatten())) / 2


def load(out: Path, arm: str):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    ckpt = torch.load(Path(out) / arm / "model.pt", map_location="cpu", weights_only=True)
    labels = ckpt["labels"]
    model = LexTCN(labels).eval()
    model.load_state_dict(ckpt["weights"], strict=True)

    @torch.inference_mode()
    def predict(text, guided: bool):
        if type(guided) is not bool:
            raise ValueError("guided must be a bool")
        if not text.strip():
            return set()
        r = item({"text": text}, labels, rules=guided)
        hints = r["evidence"]
        if hints is None:
            hints = torch.zeros(len(r["offsets"]), len(SOURCES) * len(labels) * 3)
        logits = model(r["ids"][None], r["chars"][None], hints.float()[None],
                       torch.tensor([float(guided)]))
        tags = logits[0].argmax(-1).tolist()
        return {(r["offsets"][a][0], r["offsets"][b - 1][1], labels[k])
                for a, b, k in tcn.spans(tags)}

    return predict


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("Local CUDA GPU required for this pilot")
    if args.out.exists():
        raise FileExistsError(args.out)
    # Only these two corpus files are opened. The manifest's other input hashes
    # are historical provenance, not files that this training job reads.
    corpus_manifest = json.loads((C200 / "manifest.json").read_bytes())
    labels = corpus_manifest["labels"]
    if len(set(labels)) != 70:
        raise ValueError("Expected 70 classes")
    train_hash = file_hash(C200 / "train.jsonl")
    if train_hash != TRAIN_SHA or train_hash != corpus_manifest["train_sha"]:
        raise ValueError("C200 train hash mismatch")
    with (C200 / "train.jsonl").open() as stream:
        rows, strata = select(map(json.loads, stream), args.rows, args.seed)
    selected_ids = [r["id"] for r in rows]
    selected_hash = digest(packed(sorted(selected_ids)))
    items = [item(r, labels) for r in rows]
    if any(not (r["y"] >= 0).any() for r in items):
        raise ValueError("Document has no supervised tokens")
    counts = Counter(e["type"] for r in rows for e in r["entities"])
    if set(counts) != set(labels):
        raise ValueError("Natural sample missing classes; do not silently resample")
    schedules = []
    rng = random.Random(args.seed)
    for _ in range(args.epochs):
        order = list(range(len(items)))
        rng.shuffle(order)
        schedules.append([order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)])
    torch.manual_seed(args.seed)
    initial = LexTCN(labels).state_dict()
    initial_hash = state_hash(initial)
    args.out.mkdir(parents=True)
    (args.out / "selected_ids.json").write_bytes(packed(selected_ids))
    (args.out / "selected_train.jsonl").write_bytes(b"".join(packed(r) for r in rows))
    (args.out / "batches.json").write_bytes(packed(schedules))
    torch.save({"weights": initial, "labels": labels}, args.out / "initial.pt")
    source_files = [Path(__file__), *[Path(m.__file__) for m in
                    (pii_rules, v3_fields, v3_lexicon, sys.modules["pii_names"],
                     sys.modules["pii_checks"], sys.modules["lex_features"],
                     sys.modules["lex_run"], tcn, sys.modules["corpus"])]]
    meta = {"format_version": 1, "status": "training", "argv": sys.argv,
            "labels": labels, "seed": args.seed, "rows": len(rows), "epochs": args.epochs,
            "batch_size_documents": args.batch_size, "views_per_document": 2,
            "train_sha256": train_hash, "selected_ids_sha256": selected_hash,
            "selected_ids_hash_format": "SHA256 of sorted ID JSON, UTF-8, sort_keys=True, trailing newline",
            "selected_train_sha256": file_hash(args.out / "selected_train.jsonl"),
            "batch_schedule_sha256": file_hash(args.out / "batches.json"),
            "initial_state_sha256": initial_hash, "strata": strata, "spans_per_class": dict(counts),
            "expanded_gold_boundaries": sum(r["expanded"] for r in items),
            "ignored_conflicting_tokens": sum(int((r["y"] == -100).sum()) for r in items),
            "tokens_per_epoch": sum(int((r["y"] >= 0).sum()) for r in items),
            "truncated_documents": 0, "optimizer": "AdamW", "lr": args.lr,
            "weight_decay": 0.01, "betas": [0.9, 0.999], "clip_grad_norm": 1.0,
            "loss": "mean of two token-mean CE losses", "precision": "fp32",
            "model": "Lex(11), width 64, char CNN, 4 dilated depthwise TCN blocks, 141 BIO tags",
            "rule_channels": "source(raw,field,lexicon) x 70 types x (overlap,start,end), then available",
            "evidence_policy": "all deterministic proposals, including unpublished/competing spans",
            "evaluation_access": False, "pretrained": False, "oof": False,
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "threads": args.threads,
            "deterministic_algorithms": True,
            "code_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in source_files}, "arms": {}}
    manifest_path = args.out / "metadata.json"
    manifest_path.write_bytes(packed(meta))
    print(f"Selected {len(rows)} documents; ID sha256={selected_hash}; preparing matched CUDA arms", flush=True)
    for arm, views in ARMS.items():
        torch.manual_seed(args.seed)
        model = LexTCN(labels)
        model.load_state_dict(initial, strict=True)
        if state_hash(model.state_dict()) != initial_hash:
            raise RuntimeError("Initialization mismatch")
        model.to("cuda").train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        started = time.monotonic()
        losses, updates = [], 0
        for epoch, batches in enumerate(schedules, 1):
            total = torch.zeros((), device="cuda")
            for indices in batches:
                inputs, y = batch([items[i] for i in indices], views, "cuda")
                optimizer.zero_grad(set_to_none=True)
                loss = paired_loss(model(*inputs), y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss; abort matched pilot")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total += loss.detach()
                updates += 1
            losses.append(float(total) / len(batches))
            print(f"{arm} epoch={epoch}/{args.epochs} steps={updates} mean_batch_CE={losses[-1]:.6f}", flush=True)
        torch.cuda.synchronize()
        folder = args.out / arm
        folder.mkdir()
        checkpoint = folder / "model.pt"
        torch.save({"weights": model.cpu().state_dict(), "labels": labels, "arm": arm,
                    "optimizer": optimizer.state_dict(), "updates": updates,
                    "initial_state_sha256": initial_hash, "selected_ids_sha256": selected_hash}, checkpoint)
        stats = {"views": list(views), "updates": updates, "epoch_mean_batch_ce": losses,
                 "document_exposures": len(rows) * args.epochs,
                 "view_exposures": 2 * len(rows) * args.epochs,
                 "supervised_token_exposures": 2 * args.epochs * meta["tokens_per_epoch"],
                 "initial_state_sha256": initial_hash, "selected_ids_sha256": selected_hash,
                 "batch_schedule_sha256": meta["batch_schedule_sha256"],
                 "checkpoint_sha256": file_hash(checkpoint), "seconds": time.monotonic() - started}
        (folder / "metadata.json").write_bytes(packed(stats))
        meta["arms"][arm] = stats
        manifest_path.write_bytes(packed(meta))
        del model, optimizer
    expected = sum(map(len, schedules))
    if {s["updates"] for s in meta["arms"].values()} != {expected}:
        raise RuntimeError("Unmatched optimizer steps")
    meta["status"] = "complete"
    manifest_path.write_bytes(packed(meta))
    print(f"Complete: {args.out}; {expected} updates per arm", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if min(args.rows, args.epochs, args.batch_size, args.threads) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Invalid training budget")
    run(args)


if __name__ == "__main__":
    main()
