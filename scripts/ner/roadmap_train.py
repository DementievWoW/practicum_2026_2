"""E4 train-only matched continuation of the existing cycle tiny2-70 checkpoint.

Run with --plan-only to report the audited selection and expected update counts
without fitting or writing an artifact. Training takes no evaluation inputs.
The audit JSON contains pilot_sha256 (general and targeted file digests) and
excluded_train_ids (cycle row IDs). The input pilot files contain accepted rows only.
"""

import argparse
import hashlib
import json
import random
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from math import lcm
from pathlib import Path


NER = Path(__file__).resolve().parents[2] / "experiments/ner"
CYCLE = NER / "cycle"
PILOT = NER / "ml_scraber/roadmap/pilot-v2"
INITIAL = CYCLE / "bert/tiny2-70"
ARMS = ("control", "general", "targeted")
SOURCES = ("cycle", "general", "targeted")
MIN_ROWS = 500


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().replace("\u0451", "\u0435").split())


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows_from_bytes(data, source):
    rows = {}
    for number, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        error = f"{source}:{number}: invalid row schema or duplicate ID"
        require(isinstance(row, dict), error)
        ident, text, family = (row.get(key) for key in ("id", "text", "family_id"))
        require(isinstance(ident, str) and ident.strip() and ident not in rows
                and isinstance(text, str) and normalized(text)
                and isinstance(row.get("entities"), list), error)
        if source != "cycle":
            require(isinstance(family, str) and family.strip(), error)
        elif family is not None:
            require(isinstance(family, str) and family.strip(), error)
        rows[ident] = row
    return rows


def id_set(value, rows, key):
    require(isinstance(value, list) and all(isinstance(item, str) for item in value),
            f"Audit {key} must be a list of IDs")
    result = set(value)
    require(len(result) == len(value) and result <= rows.keys(),
            f"Audit {key} contains repeated or unknown IDs")
    return result


def audited_rows(paths, audit):
    """The root audit supplies only IDs and training-input hashes, never control text."""
    hashes = audit.get("pilot_sha256", {})
    require(isinstance(hashes, dict) and set(hashes) == set(ARMS[1:])
            and "excluded_train_ids" in audit, "Audit must pin both pilot files and list cycle exclusions")
    input_hashes = {}
    raw, allowed, counts = {}, {}, {}
    for source in SOURCES:
        data = paths[source].read_bytes()
        input_hashes[source] = sha256(data)
        if source != "cycle":
            require(input_hashes[source] == hashes[source], f"Root audit hash mismatch for {source}")
        rows = raw[source] = rows_from_bytes(data, source)
        if source == "cycle":
            exclusions = id_set(audit["excluded_train_ids"], rows, "excluded_train_ids")
            ids = rows.keys() - exclusions
        else:
            ids = rows.keys()
        allowed[source] = [row for ident, row in rows.items() if ident in ids]
        counts[source] = {"input": len(rows), "audit_excluded": len(rows) - len(ids)}
    return raw, allowed, counts, input_hashes


def overlap_filter(raw, allowed, counts):
    # Pilot examples must be novel relative to the entire original checkpoint corpus,
    # even if a matching old row would not be used in the control arm.
    references = {"cycle": raw["cycle"].values(), **{arm: allowed[arm] for arm in ARMS[1:]}}
    texts = {key: {normalized(r["text"]) for r in rows} for key, rows in references.items()}
    families = {key: {r["family_id"] for r in rows if r.get("family_id")}
                for key, rows in references.items()}
    pools = {}
    for source in SOURCES:
        others = [key for key in SOURCES if key != source]
        other_texts = set().union(*(texts[key] for key in others))
        other_families = set().union(*(families[key] for key in others))
        counters = Counter()
        pools[source] = []
        for row in allowed[source]:
            if row.get("family_id") in other_families:
                counters["cross_source_family"] += 1
            elif normalized(row["text"]) in other_texts:
                counters["cross_source_exact"] += 1
            else:
                pools[source].append(row)
        counts[source].update(cross_source_family=counters["cross_source_family"],
                              cross_source_exact=counters["cross_source_exact"])
    return pools


@dataclass
class Example:
    row: dict
    window: tuple
    types: Counter
    expanded: int


def encode_pool(rows, tokenizer, begins, max_length, seed, counts):
    import cycle_bert as bert

    result, seen, rejected = [], set(), Counter()
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    for row in rows:
        key = normalized(row["text"])
        if key in seen:
            rejected["within_source_exact"] += 1
            continue
        expected = Counter()
        spans = []
        for entity in row["entities"]:
            name, start, end = entity["type"], entity["start"], entity["end"]
            require(name in begins and type(start) is int and type(end) is int
                    and 0 <= start < end <= len(row["text"]), "Invalid training span or class")
            expected[name] += 1
            spans.append((start, end, name))
        ids, offsets = bert._pieces(row["text"], tokenizer)
        if not ids:
            rejected["no_tokens"] += 1
            continue
        if len(ids) + 2 > max_length:
            rejected["over_token_budget"] += 1
            continue
        tags = bert._targets(row["text"], offsets, row["entities"], begins)
        decoded = bert._decode(offsets, tags, list(begins))
        if Counter(name for _, _, name in decoded) != expected:
            rejected["unrepresentable_targets"] += 1
            continue
        window, = bert._windows(ids, tokenizer, max_length, tags)
        result.append(Example(row, window, expected, len(set(spans) - decoded)))
        seen.add(key)
    counts.update({key: rejected[key] for key in ("within_source_exact", "no_tokens",
                   "over_token_budget", "unrepresentable_targets")}, eligible=len(result))
    return result


def select(pools, names, requested, batch_size, seed):
    old = pools["cycle"]
    feasible = min(requested, len(old), 2 * len(pools["general"]), 2 * len(pools["targeted"]))
    quantum = lcm(2, batch_size)
    rows = feasible // quantum * quantum
    require(rows >= MIN_ROWS, f"Only {rows} matched rows per arm; need at least {MIN_ROWS}")
    half = rows // 2
    # Reserve coverage in the shared half before filling from the seeded old pool.
    missing, required, remaining = set(names), [], []
    for example in old:
        if missing.intersection(example.types):
            required.append(example)
            missing.difference_update(example.types)
        else:
            remaining.append(example)
    require(not missing and len(required) <= half,
            f"Cannot cover all classes in the common pool ({len(missing)} missing)")
    fill = half - len(required)
    common = required + remaining[:fill]
    replacements = {"control": remaining[fill:fill + half],
                    **{arm: pools[arm][:half] for arm in ARMS[1:]}}
    permutation = list(range(rows))
    random.Random(seed).shuffle(permutation)
    arms = {}
    for arm, replacement in replacements.items():
        ordered = common + replacement
        require(len(ordered) == rows and len({normalized(r.row["text"]) for r in ordered}) == rows,
                f"Invalid matched composition for {arm}")
        arms[arm] = [ordered[i] for i in permutation]
    return common, arms


def rows_bytes(examples):
    return b"".join(json_bytes(example.row) for example in examples)


def train_arm(args, arm, examples, out, config, tokenizer, start_state, meta):
    import cycle_bert as bert

    torch = bert.torch
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    encoder = bert.AutoModelForTokenClassification.from_config(config)
    encoder.load_state_dict(start_state, strict=True)
    encoder = encoder.to(device).train()
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, fused=device.type == "cuda")
    windows = [example.window for example in examples]
    rng = random.Random(args.seed)
    updates = 0
    order_hashes = []
    started = time.monotonic()
    for epoch in range(args.epochs):
        batches = bert._batch_indices(windows, args.batch_size, rng)
        require(all(len(batch) == args.batch_size for batch in batches)
                and sorted(i for batch in batches for i in batch) == list(range(len(examples))),
                f"Invalid batch schedule for {arm}")
        order_hashes.append(sha256(json_bytes(batches)))
        total_loss = torch.zeros((), device=device)
        for indices in batches:
            batch = bert._batch([windows[i] for i in indices], tokenizer.pad_token_id,
                                args.max_length, device)
            optimizer.zero_grad(set_to_none=True)
            # FP32 has no GradScaler skips. Abort rather than spend an unequal update budget.
            loss = encoder(**batch).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss for {arm} after {updates} updates")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            total_loss += loss.detach()
        print(f"{arm} epoch {epoch + 1}/{args.epochs}: loss={total_loss.item() / len(batches):.5f}",
              flush=True)
    expected = args.epochs * (len(examples) // args.batch_size)
    require(updates == expected, f"Unmatched optimizer updates for {arm}: {updates}/{expected}")
    require(all(torch.isfinite(p).all().item() for p in encoder.parameters()),
            f"Non-finite final parameters for {arm}")

    root = out / arm / "tiny2-70"
    root.mkdir(parents=True)
    weight_path = root / "weights.pt"
    torch.save(encoder.cpu().state_dict(), weight_path)
    stats = {"updates": updates, "epoch_batch_index_sha256": order_hashes,
             "rows_seen": updates * args.batch_size, "weights_sha256": file_sha256(weight_path),
             "seconds": time.monotonic() - started}
    (root / "metadata.json").write_bytes(json_bytes({**meta, **stats}))
    return stats


def run(args):
    import cycle_bert as bert

    torch = bert.torch
    if not args.plan_only and args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu or a CUDA-enabled runtime")
    paths = {"cycle": CYCLE / "data/train.jsonl", **{arm: PILOT / f"{arm}.jsonl" for arm in ARMS[1:]}}
    audit_data = args.audit.read_bytes()
    audit = json.loads(audit_data)
    raw, allowed, counts, input_hashes = audited_rows(paths, audit)
    pools = overlap_filter(raw, allowed, counts)
    del raw, allowed

    start_meta_data = (INITIAL / "metadata.json").read_bytes()
    start_meta = json.loads(start_meta_data)
    start_weights = INITIAL / "weights.pt"
    label_data = (CYCLE / "data/labels.json").read_bytes()
    label_map = json.loads(label_data)
    names = [label_map[str(i)] for i in range(1, 71)]
    require(all(isinstance(name, str) and name for name in names) and len(set(names)) == 70,
            "Invalid 70-class map")
    repo, options = bert._options("tiny2")
    revision = options["revision"]
    require((start_meta["format_version"], start_meta["model"], start_meta["repo"],
             start_meta["revision"], start_meta["labels"], start_meta["train_sha256"])
            == (1, "tiny2", repo, revision, names, input_hashes["cycle"]),
            "Cycle checkpoint is not the matching tiny2-70 training artifact")
    offline_options = {**options, "local_files_only": True}
    tokenizer = bert.AutoTokenizer.from_pretrained(repo, use_fast=True, **offline_options)
    config = bert.AutoConfig.from_pretrained(repo, **offline_options, **bert._tag_maps(names))
    require(tokenizer.is_fast and tokenizer.num_special_tokens_to_add(pair=False) == 2,
            "Expected fast tiny2 tokenizer with two special tokens")
    require(args.max_length <= min(config.max_position_embeddings, tokenizer.model_max_length),
            "Token budget exceeds initial model/tokenizer capacity")
    begins = {name: 2 * i + 1 for i, name in enumerate(names)}
    encoded = {source: encode_pool(pools[source], tokenizer, begins, args.max_length,
                                   args.seed, counts[source]) for source in SOURCES}
    common, arms = select(encoded, names, args.rows, args.batch_size, args.seed)
    row_count = 2 * len(common)
    updates = args.epochs * (row_count // args.batch_size)
    manifest = {
        "format_version": 1,
        "start": {"path": str(INITIAL.relative_to(NER.parent.parent)), "model": "tiny2",
                  "repo": repo, "revision": revision, "weights_sha256": file_sha256(start_weights),
                  "metadata_sha256": sha256(start_meta_data)},
        "audit_sha256": sha256(audit_data), "input_sha256": input_hashes,
        "labels_sha256": sha256(label_data), "label_count": len(names), "sources": counts,
        "requested_rows_per_arm": args.rows, "rows_per_arm": row_count,
        "common_rows": len(common), "common_sha256": sha256(rows_bytes(common)),
        "replacement_rows_per_arm": len(common), "expected_updates_per_arm": updates,
        "batch_size": args.batch_size, "max_length": args.max_length, "seed": args.seed,
        "epochs": args.epochs, "lr": args.lr, "device": args.device, "precision": "fp32",
        "torch_version": str(torch.__version__), "arms": {},
    }
    for arm, examples in arms.items():
        types = Counter()
        for example in examples:
            types.update(example.types)
        require(set(types) == set(names), f"Class coverage mismatch in {arm}")
        manifest["arms"][arm] = {
            "train_sha256": sha256(rows_bytes(examples)), "rows": len(examples),
            "windows": len(examples), "truncated_rows": 0,
            "replacement_source": "cycle" if arm == "control" else arm,
            "expanded_boundaries": sum(example.expanded for example in examples),
            "train_tokens": sum(len(example.window[0]) - 2 for example in examples),
            "train_mentions_per_type": types,
        }
    if args.plan_only:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    torch.set_num_threads(1)
    with start_weights.open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == manifest["start"]["weights_sha256"],
                "Starting weights changed after preflight")
        handle.seek(0)
        start_state = torch.load(handle, weights_only=True, map_location="cpu")
    base_meta = {"format_version": 1, "model": "tiny2", "repo": repo, "revision": revision,
                 "labels": names, "initial_weights_sha256": manifest["start"]["weights_sha256"],
                 "max_length": args.max_length, "epochs": args.epochs, "seed": args.seed,
                 "device": args.device, "batch_size": args.batch_size, "lr": args.lr}
    # Keep incomplete fits out of the public output path.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".roadmap-train-", dir=args.out.parent) as tmp:
        out = Path(tmp) / "run"
        for arm, examples in arms.items():
            arm_meta = manifest["arms"][arm]
            arm_meta.update(train_arm(args, arm, examples, out, config, tokenizer, start_state,
                                      {**base_meta, **arm_meta}))
        require({meta["updates"] for meta in manifest["arms"].values()} == {updates},
                "Optimizer update counts differ across arms")
        (out / "manifest.json").write_bytes(json_bytes(manifest))
        require(not args.out.exists(), "Output already exists")
        out.rename(args.out)
    print(f"Wrote {args.out}: {row_count} rows and {updates} updates per arm", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=PILOT / "audit.json", help="root training-only audit JSON")
    parser.add_argument("--out", type=Path, help="new output root for the three arm checkpoints")
    parser.add_argument("--plan-only", action="store_true", help="tokenize and match, but do not fit or write")
    parser.add_argument("--rows", type=int, default=8000, help="maximum rows per arm")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512, help="token budget including specials")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if not args.plan_only and (args.out is None or args.out.exists()):
        parser.error("training requires a nonexistent --out directory")
    if (args.rows < MIN_ROWS or args.batch_size < 1 or args.epochs < 1
            or not 3 <= args.max_length <= 512 or not 0 < args.lr < float("inf")):
        parser.error("invalid rows, batch size, epoch count, token budget or learning rate")
    run(args)


if __name__ == "__main__":
    main()
