"""Bounded-memory, CRF-free scraber scaling experiment. No data read on import.

Fit/calibrate/dev: scraber80.py --size 80000 --device cuda
Matched control:  scraber80.py --size 1696 --device cuda
Frozen holdout:   scraber80.py --size 80000 --device cuda --final
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path

import scraber as s

ROOT = s.ROOT
DATA = ROOT / "experiments/ner/ml_scraber/data"
OUT = ROOT / "experiments/ner/ml_scraber/scale"
STRICT = ROOT / "experiments/ner/dual-v3/strict.jsonl"
LABELS = ROOT / "experiments/ner/dual-v3/labels.json"
MODES = ("rules", "retype", "combined")
GRID = (0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
SEED = 17


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(text):
    # Хеш текста нужен для поиска дубликатов.
    # Exact equality after NFKC, case folding, and whitespace normalization.
    return hashlib.sha256(" ".join(unicodedata.normalize("NFKC", text)
                                   .casefold().split()).encode()).hexdigest()


def inventory():
    values = json.loads(LABELS.read_text(encoding="utf-8"))
    labels = tuple(values[str(i)] for i in range(1, 52))
    if len(set(labels)) != 51:
        raise ValueError("Official inventory must contain 51 distinct labels")
    return labels, set(values.values())


class Foundation(s.Foundation):
    """Inherit deterministic proposals, never initialize or load learned CRF."""

    def __init__(self):
        import pii_rules
        import v3_run

        self.labels, self.all_labels = inventory()
        # CRF здесь не используется.
        self.crf = None
        self.pool = v3_run.pool
        self.rules = pii_rules


def project(row, labels, all_labels):
    if not isinstance(row["text"], str) or "id" not in row:
        raise ValueError("Invalid document")
    entities, targets = [], {}
    for entity in row["entities"]:
        a, b, label = entity["start"], entity["end"], entity["type"]
        if (type(a) is not int or type(b) is not int
                or not 0 <= a < b <= len(row["text"]) or label not in all_labels):
            raise ValueError("Invalid entity or unknown official type")
        if label not in labels:
            continue
        if (a, b) in targets and targets[a, b] != label:
            raise ValueError("Multitype gold at one interval")
        targets[a, b] = label
        entities.append({"start": a, "end": b, "type": label})
    # Deliberately discard partial-supervision metadata: all 51 classes are scored.
    return {"id": row["id"], "text": row["text"], "entities": entities,
            **({"family_id": row["family_id"]} if "family_id" in row else {})}


class Documents:
    """Only byte offsets and hashes are retained, never the training corpus."""

    def __init__(self, path, labels, all_labels, size=None, expected=None,
                 require_family=False):
        self.path, self.labels, self.all_labels = Path(path), labels, all_labels
        offsets = []
        with self.path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.strip():
                    offsets.append(offset)
        if expected is not None and len(offsets) != expected:
            raise ValueError(f"Expected {expected} source documents, got {len(offsets)}")
        if size is not None:
            if len(offsets) < size:
                raise ValueError("Insufficient source documents")
            random.Random(SEED).shuffle(offsets)
            offsets = offsets[:size]
        if not offsets:
            raise ValueError("Empty split")
        self.offsets = offsets
        self.hashes, ids, self.coverage = set(), set(), Counter()
        selected = hashlib.sha256()
        for row in self:
            if require_family and not isinstance(row.get("family_id"), (str, int)):
                raise ValueError("Holdout requires family_id")
            identity = s.digest(row["id"])
            if identity in ids:
                raise ValueError("Duplicate document ID")
            ids.add(identity)
            h = text_hash(row["text"])
            self.hashes.add(h)
            selected.update(s.digest(row).encode())
            self.coverage.update(e["type"] for e in row["entities"])
        self.manifest = {"path": str(self.path.resolve()), "sha256": file_hash(self.path),
                         "documents": len(offsets), "selected_sha256": selected.hexdigest(),
                         "normalized_text_hashes": sorted(self.hashes),
                         "coverage": dict(self.coverage),
                         "duplicate_normalized_texts": len(offsets) - len(self.hashes)}

    def __iter__(self):
        with self.path.open("rb") as handle:
            for offset in self.offsets:
                handle.seek(offset)
                yield project(json.loads(handle.readline()), self.labels, self.all_labels)

    def __len__(self):
        return len(self.offsets)


def require_classes(rows, labels):
    missing = set(labels) - set(rows.coverage)
    if missing:
        raise ValueError(f"All 51 classes required; missing {sorted(missing)}")


def audit(manifests):
    result = {}
    for (a, left), (b, right) in itertools.combinations(manifests.items(), 2):
        shared = set(left["normalized_text_hashes"]) & set(right["normalized_text_hashes"])
        result[f"{a}/{b}"] = len(shared)
        if shared:
            raise ValueError(f"Normalized text overlap: {a}/{b}: {len(shared)}")
    return result


def examples(row, foundation, jitter_cap):
    text = row["text"]
    pool = foundation.propose(text)
    targets = {(a, b): k for a, b, k in s.gold_set(row)}
    # Natural negatives are never dropped. Only extra jitter negatives are capped.
    jitter = set()
    for interval in sorted(set(pool) | set(targets)):
        jitter.update(s.variants(text, interval, 2))
    jitter.difference_update(set(pool) | set(targets))
    salt = text_hash(text)
    jitter = sorted(jitter, key=lambda ab: (s.digest([SEED, salt, ab]), ab))[:jitter_cap]
    for interval in sorted(set(pool) | set(targets) | set(jitter)):
        yield s.features(text, interval, pool), targets.get(interval, s.NONE)


def batches(items, size):
    iterator = iter(items)
    while batch := list(itertools.islice(iterator, size)):
        yield batch


def hasher(width):
    from sklearn.feature_extraction import FeatureHasher

    return FeatureHasher(n_features=width, input_type="dict", dtype="float32")


def tensors(matrix, device):
    import torch

    return (torch.as_tensor(matrix.indices.astype("int64"), device=device),
            torch.as_tensor(matrix.indptr.astype("int64"), device=device),
            torch.as_tensor(matrix.data, device=device))


def logits(weight, bias, matrix, device):
    import torch.nn.functional as F

    indices, offsets, values = tensors(matrix, device)
    return F.embedding_bag(indices, weight, offsets, mode="sum",
                           per_sample_weights=values, include_last_offset=True) + bias


class Engine:
    def __init__(self, foundation, width=65536, device="cpu"):
        import torch

        self.foundation, self.width, self.device = foundation, width, device
        self.classes = (s.NONE, *sorted(foundation.labels))
        self.hasher = hasher(width)
        self.weight = torch.nn.Parameter(torch.zeros(width, len(self.classes), device=device))
        self.bias = torch.nn.Parameter(torch.zeros(len(self.classes), device=device))
        self.thresholds, self.metadata = {}, {}

    def to(self, device):
        import torch

        self.weight = torch.nn.Parameter(self.weight.detach().to(device))
        self.bias = torch.nn.Parameter(self.bias.detach().to(device))
        self.device = device
        return self

    def encode(self, features):
        # Stable collision summation even when detector votes came from sets.
        return self.hasher.transform(dict(sorted(f.items())) for f in features)

    def score(self, text, mode, batch_size=512):
        import torch

        if mode not in ("retype", "combined"):
            raise ValueError("Only selected learned mode can be scored")
        pool = self.foundation.propose(text)
        intervals = sorted(pool if mode == "retype" else s.expand(text, pool, 2))
        result = {}
        with torch.inference_mode():
            for chunk in batches(intervals, batch_size):
                matrix = self.encode(s.features(text, ab, pool) for ab in chunk)
                probs = logits(self.weight, self.bias, matrix, self.device).softmax(-1)
                # All official types are compatible for retyping. NONE is not a type.
                values, indices = probs[:, 1:].max(-1)
                for (a, b), p, k in zip(chunk, values.cpu().tolist(), indices.cpu().tolist()):
                    result[a, b, self.classes[k + 1]] = p
        return result

    def predict(self, text, mode):
        if mode == "rules":
            return self.foundation.raw(text)
        return s.wis(self.score(text, mode), self.thresholds[mode])


def fit(rows, foundation, device, epochs=3, batch_size=512, jitter_cap=64,
        width=65536, lr=0.01):
    import torch

    require_classes(rows, foundation.labels)
    torch.manual_seed(SEED)
    engine = Engine(foundation, width, device)
    optimizer = torch.optim.AdamW([engine.weight, engine.bias], lr=lr)
    classes = {label: i for i, label in enumerate(engine.classes)}
    history = []
    for epoch in range(epochs):
        items = (item for row in rows for item in examples(row, foundation, jitter_cap))
        counts, total, loss_sum = Counter(), 0, 0.0
        for batch in batches(items, batch_size):
            x, y = zip(*batch)
            matrix = engine.encode(x)
            target = torch.tensor([classes[k] for k in y], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                logits(engine.weight, engine.bias, matrix, device), target)
            loss.backward()
            optimizer.step()
            counts.update(y)
            total += len(y)
            loss_sum += float(loss.detach()) * len(y)
        if not counts[s.NONE]:
            raise ValueError("Training requires negative intervals")
        history.append({"epoch": epoch + 1, "examples": total,
                        "loss": loss_sum / total, "class_counts": dict(counts)})
        print(json.dumps(history[-1], sort_keys=True), flush=True)
    return engine, history


class Metrics:
    """Official >=0.5 IoU matching Q, macro-averaged over ALL 51 labels."""

    def __init__(self, labels):
        self.counts = {k: [0, 0, 0, 0.0] for k in labels}
        self.documents = self.exact_docs = self.empty = self.empty_fp = 0

    def add(self, row, pred):
        from scipy.optimize import linear_sum_assignment

        gold, pred = s.gold_set(row), set(pred)
        self.documents += 1
        self.exact_docs += pred == gold
        self.empty += not gold
        self.empty_fp += not gold and bool(pred)
        for label, c in self.counts.items():
            g = sorted(x for x in gold if x[2] == label)
            p = sorted(x for x in pred if x[2] == label)
            c[0] += len(g)
            c[1] += len(p)
            c[2] += len(set(g) & set(p))
            if not g or not p:
                continue
            bonus = min(len(g), len(p)) + 1
            matrix = [[max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))
                       for c, d, _ in g] for a, b, _ in p]
            scores = [[bonus + iou if iou >= 0.5 else 0 for iou in r] for r in matrix]
            ii, jj = linear_sum_assignment(scores, maximize=True)
            c[3] += sum(max(0, scores[i][j] - bonus) for i, j in zip(ii, jj))

    def report(self):
        gold, pred, tp, _ = map(sum, zip(*self.counts.values()))
        return {"Q": statistics.mean(2 * overlap / max(g + p, 1)
                                      for g, p, _, overlap in self.counts.values()),
                "exact_f1": 2 * tp / max(gold + pred, 1), "TP": tp,
                "FP": pred - tp, "FN": gold - tp, "documents": self.documents,
                "exact_documents": self.exact_docs,
                "exact_document_rate": self.exact_docs / max(self.documents, 1),
                "empty": self.empty, "empty_fp": self.empty_fp,
                "per_class": {k: {"gold": g, "pred": p, "tp": t, "FP": p - t,
                                  "recall": t / g if g else None,
                                  "exact_f1": 2 * t / max(g + p, 1),
                                  "Q": 2 * o / max(g + p, 1)}
                              for k, (g, p, t, o) in self.counts.items()}}


def calibrate(engine, rows, fp_penalty=0.05):
    require_classes(rows, engine.foundation.labels)
    grids = {}
    for mode in MODES[1:]:
        meters = [Metrics(engine.foundation.labels) for _ in GRID]
        for row in rows:
            scores = engine.score(row["text"], mode)
            for threshold, meter in zip(GRID, meters):
                meter.add(row, s.wis(scores, threshold))
        grid = [{"threshold": threshold, **meter.report()}
                for threshold, meter in zip(GRID, meters)]
        # Penalize exact-span FP per document, including on nonempty documents.
        for entry in grid:
            entry["objective"] = entry["Q"] - fp_penalty * entry["FP"] / entry["documents"]
        best = max(grid, key=lambda r: (r["objective"], r["exact_f1"], -r["FP"], r["threshold"]))
        engine.thresholds[mode] = best["threshold"]
        grids[mode] = grid
    return grids


def evaluate(engine, rows):
    # Independently time complete CPU inference for each selected mode.
    previous_device = engine.device
    engine.to("cpu")
    result = {}
    for mode in MODES:
        for row in itertools.islice(iter(rows), 3):
            engine.predict(row["text"], mode)
        meter, wall, cpu = Metrics(engine.foundation.labels), [], []
        for row in rows:
            start, process = time.perf_counter(), time.process_time()
            pred = engine.predict(row["text"], mode)
            cpu.append((time.process_time() - process) * 1000)
            wall.append((time.perf_counter() - start) * 1000)
            meter.add(row, pred)
        result[mode] = meter.report()
        result[mode]["cpu_inference"] = {
            "device": "cpu", "documents": len(wall),
            "mean_cpu_ms": statistics.mean(cpu), "mean_wall_ms": statistics.mean(wall),
            "median_wall_ms": statistics.median(wall),
            "p95_wall_ms": sorted(wall)[math.ceil(0.95 * len(wall)) - 1]}
    engine.to(previous_device)
    return result


def source_hashes():
    hashes = s.source_hashes()
    hashes["scraber80"] = file_hash(Path(__file__))
    hashes["official_labels"] = file_hash(LABELS)
    hashes["proposal_class_inventory"] = file_hash(ROOT / "extracted/docs/classes.md")
    return hashes


def save(engine, path):
    import torch

    if set(engine.thresholds) != set(MODES[1:]):
        raise ValueError("Calibrate before freezing")
    artifact = {"format": 1, "width": engine.width, "labels": list(engine.foundation.labels),
                "classes": list(engine.classes), "thresholds": engine.thresholds,
                "metadata": engine.metadata, "source_hashes": source_hashes(),
                "weight": engine.weight.detach().cpu(), "bias": engine.bias.detach().cpu()}
    with Path(path).open("xb") as handle:
        torch.save(artifact, handle)
    return file_hash(path)


def load(path, device="cpu"):
    import torch

    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact["format"] != 1 or artifact["source_hashes"] != source_hashes():
        raise ValueError("Frozen source/inventory mismatch")
    engine = Engine(Foundation(), artifact["width"], device)
    if (artifact["labels"] != list(engine.foundation.labels)
            or artifact["classes"] != list(engine.classes)):
        raise ValueError("Frozen label mismatch")
    with torch.no_grad():
        engine.weight.copy_(artifact["weight"])
        engine.bias.copy_(artifact["bias"])
    engine.thresholds, engine.metadata = artifact["thresholds"], artifact["metadata"]
    if set(engine.thresholds) != set(MODES[1:]):
        raise ValueError("Missing frozen thresholds")
    engine.fingerprint = file_hash(path)
    return engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(80000, 1696), default=80000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--jitter-cap", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--fp-penalty", type=float, default=0.05)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args(argv)
    if (min(args.epochs, args.batch_size) < 1 or args.jitter_cap < 0
            or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.fp_penalty) or args.fp_penalty <= 0):
        parser.error("Invalid training/calibration parameters")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    directory = OUT / str(args.size)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "model.pt"
    report_path = directory / ("final-report.json" if args.final else "dev-report.json")
    if report_path.exists() or (not args.final and checkpoint.exists()):
        raise FileExistsError("Refusing to overwrite frozen artifacts")
    with threadpool_limits(limits=1):
        if args.final:
            # Do not open train/calibration/dev, fit, or recalibrate in this branch.
            engine = load(checkpoint, args.device)
            if engine.metadata["size"] != args.size:
                raise ValueError("Frozen size mismatch")
            rows = Documents(OUT / "holdout.jsonl", engine.foundation.labels,
                             engine.foundation.all_labels, require_family=True)
            manifests = {**engine.metadata["inputs"], "final": rows.manifest}
            overlaps = audit(manifests)
            split = "final"
        else:
            foundation = Foundation()
            train = Documents(STRICT if args.size == 80000 else DATA / "fit.jsonl",
                              foundation.labels, foundation.all_labels, size=args.size,
                              expected=81959 if args.size == 80000 else 1696)
            calibration = Documents(DATA / "calibration.jsonl", foundation.labels,
                                    foundation.all_labels)
            rows = Documents(DATA / "dev.jsonl", foundation.labels, foundation.all_labels)
            manifests = {"train": train.manifest, "calibration": calibration.manifest,
                         "dev": rows.manifest}
            overlaps = audit(manifests)
            engine, history = fit(train, foundation, args.device, args.epochs,
                                  args.batch_size, args.jitter_cap, lr=args.lr)
            grid = calibrate(engine, calibration, args.fp_penalty)
            engine.metadata = {"size": args.size, "seed": SEED, "radius": 2,
                               "feature_hashing": {"width": engine.width,
                                                   "alternate_sign": True},
                               "inputs": manifests, "training": history,
                               "arguments": vars(args), "calibration_grid": grid,
                               "normalization": "NFKC/casefold/collapse-whitespace",
                               "runtime": s.runtime()}
            save(engine, checkpoint)
            engine = load(checkpoint, args.device)
            split = "dev"
        report = {"split": split, "checkpoint_sha256": engine.fingerprint,
                  "thresholds": engine.thresholds, "normalized_text_overlap": overlaps,
                  "inputs": manifests, "runtime": s.runtime(),
                  "results": evaluate(engine, rows)}
        with report_path.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, sort_keys=True, indent=2)
        print(json.dumps({"report": str(report_path), "checkpoint": str(checkpoint)}))


if __name__ == "__main__":
    main()
