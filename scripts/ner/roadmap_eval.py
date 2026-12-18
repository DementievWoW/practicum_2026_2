"""Evaluate three frozen roadmap tiny2-70 arms on exactly one pinned control split."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import time
from collections import Counter
from functools import partial
from itertools import islice
from pathlib import Path

import pii_rules
import scraber80

ARMS = ("control", "general", "targeted")
CONTROL_MANIFEST = scraber80.ROOT / "experiments/ner/ml_scraber/roadmap/manifest.json"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def sha256_arg(value):
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise argparse.ArgumentTypeError("expected a 64-digit SHA-256 digest")
    return value.lower()


def pinned_bytes(path, expected):
    data = path.read_bytes()
    if sha256(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def load_controls(manifest_path, manifest, split, labels):
    entry = manifest["splits"][split]
    if entry["path"] != f"controls/{split}.jsonl":
        raise ValueError(f"Control manifest does not point to the {split} partition")
    path = manifest_path.parent / entry["path"]
    raw = pinned_bytes(path, entry["sha256"])
    rows, ids, coverage = [], set(), Counter()
    allowed = frozenset(labels)
    for line_no, line in enumerate(raw.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        error = f"{path}:{line_no}: invalid control row"
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(error)
        ident, text, entities = row.get("id"), row.get("text"), row.get("entities")
        if (type(ident) not in (str, int) or (isinstance(ident, str) and not ident.strip())
                or ident in ids or not isinstance(text, str) or not text.strip()
                or not isinstance(entities, list) or row.get("split") != split
                or row.get("sha256") != sha256(text.encode("utf-8"))):
            raise ValueError(error)
        ids.add(ident)
        gold, seen = [], set()
        for entity in entities:
            if not isinstance(entity, dict):
                raise ValueError(f"{error}: invalid entity")
            a, b = entity.get("start"), entity.get("end")
            kind = entity.get("type", entity.get("label"))
            if (not isinstance(kind, str) or kind not in allowed
                    or ("label" in entity and entity["label"] != kind)
                    or type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text)
                    or (a, b, kind) in seen):
                raise ValueError(f"{error}: invalid entity")
            seen.add((a, b, kind))
            gold.append({"start": a, "end": b, "type": kind})
            coverage[kind] += 1
        rows.append({**row, "entities": gold})
    if (not rows or len(rows) != entry["rows"] or sum(coverage.values()) != entry["spans"]
            or dict(coverage) != entry["by_label"]):
        raise ValueError(f"Control counts do not match manifest: {path}")
    return rows


def checkpoint_specs(root, manifest, names, repo, revision):
    max_length = manifest["max_length"]
    if (manifest["format_version"] != 1 or manifest["label_count"] != 70
            or set(manifest["arms"]) != set(ARMS)
            or type(max_length) is not int or not 3 <= max_length <= 512):
        raise ValueError("Invalid training manifest for the three tiny2-70 arms")
    result = {}
    for arm in ARMS:
        directory = root / arm / "tiny2-70"
        meta_data = (directory / "metadata.json").read_bytes()
        meta = json.loads(meta_data)
        entry = manifest["arms"][arm]
        expected = {"format_version": 1, "model": "tiny2", "repo": repo, "revision": revision,
                    "labels": list(names), "initial_weights_sha256": manifest["start"]["weights_sha256"],
                    "max_length": max_length, "train_sha256": entry["train_sha256"],
                    "weights_sha256": entry["weights_sha256"],
                    "updates": manifest["expected_updates_per_arm"]}
        if any(meta.get(key) != value for key, value in expected.items()) or entry["updates"] != meta["updates"]:
            raise ValueError(f"Checkpoint metadata does not match the pinned training manifest: {directory}")
        result[arm] = {"path": str((directory / "weights.pt").resolve()),
                       "weights_sha256": expected["weights_sha256"],
                       "metadata_sha256": sha256(meta_data), "max_length": max_length}
    return result


def load_predictor(bert, spec, names, tokenizer, config):
    torch = bert.torch
    device = torch.device("cpu")
    with device:
        encoder = bert.AutoModelForTokenClassification.from_config(config)
    path = Path(spec["path"])
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != spec["weights_sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        handle.seek(0)
        state = torch.load(handle, map_location=device, weights_only=True)
    encoder.load_state_dict(state, strict=True)
    encoder.eval()
    max_length = spec["max_length"]

    @torch.inference_mode()
    def predict(text):
        ids, offsets = bert._pieces(text, tokenizer)
        windows = bert._windows(ids, tokenizer, max_length)
        tags = []
        while batch := list(islice(windows, 8)):
            tensors = bert._batch(batch, tokenizer.pad_token_id, max_length, device)
            for (window_ids, _), row in zip(batch, encoder(**tensors).logits.argmax(-1).tolist(), strict=True):
                tags.extend(row[1:len(window_ids) - 1])
        return bert._decode(offsets, tags, names)

    return predict


def rules_predict(text, allowed):
    return {(c.start, c.end, c.type) for c in pii_rules.select(pii_rules.scan(text)) if c.type in allowed}


def additive(rules, model):
    return rules | {(a, b, kind) for a, b, kind in model
                    if not any(a < y and x < b for x, y, _ in rules)}


def protected_predict(text, rules, model):
    return additive(rules(text), model(text))


def measure(rows, predictor, labels, warmup):
    inventories = {"51": labels[:51], "70": labels}
    allowed = frozenset(labels)
    subsets = {"all"} | {f"{key}:{row[key]}" for row in rows for key in ("language", "kind") if key in row}
    meters = {group: {size: scraber80.Metrics(names) for size, names in inventories.items()}
              for group in sorted(subsets)}
    projected_labels = frozenset(inventories["51"])
    for i in range(warmup):
        predictor(rows[i % len(rows)]["text"])
    wall, cpu = [], []
    for row in rows:
        started = time.perf_counter_ns()
        process = time.process_time_ns()
        pred = predictor(row["text"])
        cpu.append((time.process_time_ns() - process) / 1e6)
        wall.append((time.perf_counter_ns() - started) / 1e6)
        if any(kind not in allowed or not 0 <= a < b <= len(row["text"]) for a, b, kind in pred):
            raise ValueError(f"Invalid predicted span for document {row['id']!r}")
        # Metrics.add counts empty documents before filtering by class, so project both sides here.
        gold51 = {"entities": [entity for entity in row["entities"] if entity["type"] in projected_labels]}
        pred51 = {span for span in pred if span[2] in projected_labels}
        groups = ["all", *(f"{key}:{row[key]}" for key in ("language", "kind") if key in row)]
        for group in groups:
            meters[group]["51"].add(gold51, pred51)
            meters[group]["70"].add(row, pred)
    timing = {"device": "cpu", "documents": len(wall), "warmup_calls": warmup,
              "mean_wall_ms": statistics.mean(wall), "mean_cpu_ms": statistics.mean(cpu),
              "p50_wall_ms": statistics.median(wall),
              "p95_wall_ms": sorted(wall)[math.ceil(.95 * len(wall)) - 1],
              "docs_s": 1000 / statistics.mean(wall)}
    return {"scores": {group: {size: meter.report() for size, meter in sizes.items()}
                       for group, sizes in meters.items()}, "inference": timing}


def run(args):
    import cycle_bert as bert

    control = json.loads(pinned_bytes(args.control_manifest, args.control_sha256))
    train = json.loads(pinned_bytes(args.checkpoints / "manifest.json", args.train_sha256))
    label_data = scraber80.LABELS.read_bytes()
    label_hash = sha256(label_data)
    label_key = str(scraber80.LABELS.relative_to(scraber80.ROOT))
    if control["inputs"][label_key] != label_hash:
        raise ValueError("Canonical label map does not match the pinned control manifest")
    label_map = json.loads(label_data)
    names = tuple(label_map[str(i)] for i in range(1, 71))
    if len(label_map) != 70 or len(set(names)) != 70:
        raise ValueError("Expected 70 distinct canonical labels")
    repo, options = bert._options("tiny2")
    specs = checkpoint_specs(args.checkpoints, train, names, repo, options["revision"])
    rows = load_controls(args.control_manifest, control, args.split, names)

    bert.torch.set_num_threads(1)
    bert.torch.set_num_interop_threads(1)
    offline_options = {**options, "local_files_only": True}
    tokenizer = bert.AutoTokenizer.from_pretrained(repo, use_fast=True, **offline_options)
    config = bert.AutoConfig.from_pretrained(repo, **offline_options, **bert._tag_maps(names))
    if (not tokenizer.is_fast or tokenizer.num_special_tokens_to_add(pair=False) != 2
            or train["max_length"] > min(config.max_position_embeddings, tokenizer.model_max_length)):
        raise ValueError("Incompatible tokenizer or position budget")
    sources = ("roadmap_eval", "cycle_bert", "pii_rules", "pii_names", "pii_checks", "scraber80", "scraber")
    result = {"format_version": 1, "split": args.split, "labels": {"51": names[:51], "70": names},
              "control_manifest_sha256": args.control_sha256,
              "partition": control["splits"][args.split], "training_manifest_sha256": args.train_sha256,
              "labels_sha256": label_hash, "checkpoints": specs,
              "source_sha256": {name: scraber80.file_hash(Path(__file__).with_name(f"{name}.py"))
                                for name in sources},
              "policy": {"device": "cpu", "torch_threads": 1, "torch_version": str(bert.torch.__version__),
                         "repo": repo, "revision": options["revision"], "decode": "BIO argmax",
                         "window_overlap": 0, "projection": "after native 70-label decoding",
                         "calibration": None, "hybrid": "additive_nonoverlap" if args.hybrid else None}}
    rules = partial(rules_predict, allowed=frozenset(names))
    methods = result["methods"] = {"rules": measure(rows, rules, names, args.warmup)}
    for arm, spec in specs.items():
        predict = load_predictor(bert, spec, names, tokenizer, config)
        methods[arm] = measure(rows, predict, names, args.warmup)
        if args.hybrid:
            hybrid = partial(protected_predict, rules=rules, model=predict)
            methods[f"rules+{arm}"] = measure(rows, hybrid, names, args.warmup)
            del hybrid
        del predict
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("dev", "final"))
    parser.add_argument("--control-manifest", type=Path, default=CONTROL_MANIFEST)
    parser.add_argument("--control-sha256", required=True, type=sha256_arg, help="frozen control manifest SHA-256")
    parser.add_argument("--checkpoints", required=True, type=Path, help="roadmap_train.py output root")
    parser.add_argument("--train-sha256", required=True, type=sha256_arg, help="frozen training manifest SHA-256")
    parser.add_argument("--hybrid", action="store_true", help="also score rules plus non-overlapping model spans")
    parser.add_argument("--warmup", type=int, default=8, help="untimed calls per method (default: 8)")
    parser.add_argument("--out", required=True, type=Path, help="new JSON report path")
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.out.exists() or not args.out.parent.is_dir():
        parser.error("require nonnegative --warmup and a new --out in an existing directory")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    result = run(args)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
