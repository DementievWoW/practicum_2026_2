"""Strict offline comparison of frozen predictions. `compare` returns an aggregate report.

Only valid, complete submissions are scored; this is not the contest's recovery
mode for malformed submissions. Image keys and dimensions come from the labels.
emptyFP counts false positives on entirely unlabelled texts/pages. lostTP and
gainedTP compare the matched reference sets, not just their sizes. All reported
intervals are percentile intervals; family names are local to each modality.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import re
from runpy import run_path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CLASSES = ROOT / "extracted/docs/classes.md"
scorer = SimpleNamespace(**run_path(str(ROOT / "scripts/score.py")))
SURROGATE = re.compile(r"[\ud800-\udfff]")

SEED = 42
BATCH = 64
WEIGHTS = (0.7, 0.3)
WIN_THRESHOLD = 0.95
ARMS = ("base", "candidate")
COUNTS = ("TP", "FP", "FN", "emptyFP", "lostTP", "gainedTP")


def _require(ok, where, reason):
    if not ok:
        raise ValueError(f"{where}: {reason}")


def _object(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON member")
    return row


def _non_json_number(_):
    raise ValueError("non-JSON number")


def _records(path, role, hashes):
    digest = sha256()
    with path.open("rb") as stream:
        for line_num, raw in enumerate(stream, 1):
            digest.update(raw)
            where = f"{role}:{line_num}"
            try:
                row = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                                 parse_constant=_non_json_number)
            except (ValueError, RecursionError):
                raise ValueError(f"{where}: invalid UTF-8/JSON object") from None
            _require(isinstance(row, dict), where, "expected JSON object")
            yield where, row
    hashes[role] = digest.hexdigest()


def _string(s):
    return isinstance(s, str) and bool(s.strip()) and not SURROGATE.search(s)


def _number(x):
    try:
        return type(x) in (int, float) and isfinite(x)
    except OverflowError:
        return False


def _key(row, image, where):
    uid = row.get("id")
    _require(_string(uid), where, "expected non-empty string id")
    page = row.get("page", 0)
    if image:
        _require("page" in row and type(page) is int and page >= 0, where,
                 "expected zero-based integer page")
    return uid, page if image else 0


def _coordinates(e, limit, image, prediction, where):
    if not image:
        s, t = e.get("start"), e.get("end")
        _require(type(s) is type(t) is int and 0 <= s < t <= limit, where, "invalid span")
        return s, t
    bbox = e.get("bbox")
    _require(isinstance(bbox, list) and len(bbox) == 4 and all(map(_number, bbox)),
             where, "expected four finite bbox coordinates")
    x, y, r, b = bbox
    w, h = limit
    _require(x < r and y < b, where, "invalid bbox size")
    if prediction:
        # A box clipped to zero area stays a prediction (and is counted as FP).
        return tuple(min(max(c, 0), bound) for c, bound in zip(bbox, (w, h, w, h)))
    _require(0 <= x < r <= w and 0 <= y < b <= h, where, "reference bbox outside page")
    return tuple(bbox)


def _entities(row, limit, image, prediction, classes, where):
    items = row.get("entities")
    _require(isinstance(items, list), where, "expected entities array")
    by_class = defaultdict(list)
    for i, e in enumerate(items):
        loc = f"{where}:entities[{i}]"
        _require(isinstance(e, dict), loc, "expected entity object")
        kind = e.get("type")
        _require(isinstance(kind, str) and kind in classes, loc, "unknown class")
        if prediction:
            _require(e.get("category") == classes[kind], loc, "invalid category")
            c = e.get("confidence")
            _require(_number(c) and 0 <= c <= 1, loc, "invalid confidence")
        by_class[kind].append(_coordinates(e, limit, image, prediction, loc))
    return by_class


def _text_lengths(path, hashes):
    lengths = {}
    for where, row in _records(path, "input/text_input.jsonl", hashes):
        key = _key(row, False, where)
        text = row.get("text")
        _require(key not in lengths, where, "duplicate key")
        _require(isinstance(text, str) and len(text) <= 25000 and not SURROGATE.search(text),
                 where, "invalid text")
        lengths[key] = len(text)
    return lengths


def _labels(path, lengths, classes, image, hashes):
    gold, limits, families, pages = {}, {}, {}, defaultdict(list)
    role = f"labels/{path.name}"
    for where, row in _records(path, role, hashes):
        key = uid, page = _key(row, image, where)
        _require(key not in gold, where, "duplicate key")
        family = row.get("family")
        _require(_string(family), where, "expected non-empty string family")
        _require(families.setdefault(uid, family) == family, where, "inconsistent page family")
        if image:
            w, h = row.get("width"), row.get("height")
            _require(_number(w) and _number(h) and w > 0 and h > 0
                     and 0 < 2 * (float(w) * float(h)) < float("inf"), where, "invalid page size")
            limit = (w, h)
            pages[uid].append(page)
        else:
            _require(key in lengths, where, "unknown key")
            limit = lengths[key]
        gold[key] = _entities(row, limit, image, False, classes, where)
        limits[key] = limit
    _require(bool(gold), role, "empty labels")
    if image:
        _require(all(max(pp) == len(pp) - 1 for pp in pages.values()), role,
                 "page sequence must start at zero and have no gaps")
    else:
        _require(gold.keys() == lengths.keys(), role, "missing keys")
    return gold, limits, families


def _predictions(path, limits, classes, image, arm, hashes):
    pred = {}
    role = f"{arm}/{path.name}"
    for where, row in _records(path, role, hashes):
        key = _key(row, image, where)
        _require(key in limits, where, "unknown key")
        _require(key not in pred, where, "duplicate key")
        pred[key] = _entities(row, limits[key], image, True, classes, where)
    _require(pred.keys() == limits.keys(), role, f"missing keys ({len(limits) - len(pred)})")
    return pred


def _tallies(gold, preds, families, image):
    """Keep only per-document denominators and IoU sums for resampling."""
    iou = scorer.iou_box if image else scorer.iou_span
    kinds = sorted({k for dataset in (gold, *preds) for entities in dataset.values() for k in entities})
    columns = {k: i for i, k in enumerate(kinds)}
    docs = sorted(families)
    index = {uid: i for i, uid in enumerate(docs)}
    matrix = np.zeros((len(docs), 2, len(kinds), 2))
    counts = np.zeros((2, len(kinds), 4), dtype=np.int64)
    change = np.zeros((len(kinds), 2), dtype=np.int64)
    for key in sorted(gold):
        refs, base, candidate = (dataset[key] for dataset in (gold, *preds))
        doc = matrix[index[key[0]]]
        for k in refs.keys() | base.keys() | candidate.keys():
            c = columns[k]
            g = refs.get(k, ())
            hits = []
            for arm, predictions in enumerate((base, candidate)):
                p = predictions.get(k, ())
                pairs = scorer.match_pairs(p, g, iou)
                tp = len(pairs)
                counts[arm, c] += (tp, len(p) - tp, len(g) - tp, 0 if refs else len(p))
                doc[arm, c] += (len(p) + len(g), fsum(q for _, _, q in pairs))
                hits.append({j for _, j, _ in pairs})
            change[c] += (len(hits[0] - hits[1]), len(hits[1] - hits[0]))

    def summary(counter, changes):
        return {arm: dict(zip(COUNTS[:4], map(int, row))) for arm, row in zip(ARMS, counter)} | {
            k: int(v) for k, v in zip(COUNTS[4:], changes)}

    report = {"documents": len(docs), "families": len(set(families.values())),
              "counts": summary(counts.sum(axis=1), change.sum(axis=0)),
              "by_class": {k: summary(counts[:, i], change[i]) for i, k in enumerate(kinds)}}
    if image:
        report["pages"] = len(gold)
    return report, matrix, [families[uid] for uid in docs]


def _quality(stats):
    # F1 * mean IoU = 2 * sum(IoU) / (2TP + FP + FN).
    denom = stats[..., 0]
    active = denom > 0
    q = np.divide(2 * stats[..., 1], denom, out=np.zeros_like(denom), where=active)
    return q.sum(axis=-1) / np.maximum(1, active.sum(axis=-1))


def _by_family(matrix, families):
    names = {name: i for i, name in enumerate(sorted(set(families)))}
    grouped = np.zeros((len(names), *matrix.shape[1:]))
    np.add.at(grouped, [names[name] for name in families], matrix)
    return grouped


def _draws(matrix, samples, rng):
    n = len(matrix)
    flat = matrix.reshape(n, -1)
    if not flat.size or n == 1:
        return np.broadcast_to(_quality(matrix.sum(axis=0)), (samples, 2))
    out = np.empty((samples, 2))
    for start in range(0, samples, BATCH):
        batch = out[start:start + BATCH]
        draws = rng.integers(n, size=(len(batch), n), dtype=np.int32)
        weights = np.array([np.bincount(row, minlength=n) for row in draws], dtype=float)
        # Avoid materializing (batch, draws, classes) and avoid threaded BLAS overhead.
        stats = np.einsum("bi,ij->bj", weights, flat)
        batch[:] = _quality(stats.reshape(len(batch), *matrix.shape[1:]))
    return out


def _intervals(draws):
    def ci(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    delta = draws[:, 1] - draws[:, 0]
    return {"ci95": {"base": ci(draws[:, 0]), "candidate": ci(draws[:, 1]), "delta": ci(delta)},
            "strict_win_fraction": {"base": float(np.mean(delta < 0)),
                                    "candidate": float(np.mean(delta > 0))},
            "tie_fraction": float(np.mean(delta == 0))}


def compare(input_dir, labels_dir, base_dir, candidate_dir, samples=10000):
    """Read the specified local JSONL files and return a JSON-serializable dict."""
    _require(type(samples) is int and samples > 0, "samples", "expected positive integer")
    input_dir, labels_dir, base_dir, candidate_dir = map(Path, (input_dir, labels_dir, base_dir, candidate_dir))
    classes = scorer.load_classes(CLASSES)
    _require(bool(classes), "classes.md", "empty class list")
    hashes = {"classes.md": sha256(CLASSES.read_bytes()).hexdigest()}
    lengths = _text_lengths(input_dir / "text_input.jsonl", hashes)
    image_path = labels_dir / "imgs_labels.jsonl"
    full = image_path.exists() or image_path.is_symlink()
    report = {"schema_version": 1, "mode": "full" if full else "text_only_dev", "sha256": hashes,
              "seed": SEED, "samples": samples, "iou_threshold": scorer.IOU_THR, "parts": {}}
    bootstrap = report["bootstrap"] = {"document": {}, "family_diagnostic": {}}
    # Separate reproducible streams for each (modality, resampling unit).
    streams = iter(np.random.SeedSequence(SEED).spawn(4))
    draws = {unit: [] for unit in bootstrap}
    points = []
    for image in ((False, True) if full else (False,)):
        label = image_path if image else labels_dir / "text_labels.jsonl"
        name, prediction = ("image", "img_pred.jsonl") if image else ("text", "text_pred.jsonl")
        gold, limits, families = _labels(label, lengths, classes, image, hashes)
        preds = [_predictions(path / prediction, limits, classes, image, arm, hashes)
                 for path, arm in zip((base_dir, candidate_dir), ARMS)]
        part, matrix, doc_families = _tallies(gold, preds, families, image)
        q = _quality(matrix.sum(axis=0))
        points.append(q)
        part["Q"] = dict(zip(ARMS, q.tolist()))
        report["parts"][name] = part
        for unit in bootstrap:
            groups = matrix if unit == "document" else _by_family(matrix, doc_families)
            sample_q = _draws(groups, samples, np.random.default_rng(next(streams)))
            draws[unit].append(sample_q)
            bootstrap[unit][name] = _intervals(sample_q)

    if full:
        def weighted(parts):
            return WEIGHTS[0] * parts[0] + WEIGHTS[1] * parts[1]

        point = weighted(points)
        report["score"] = dict(zip(ARMS, point.tolist())) | {"delta": float(point[1] - point[0])}
        report["weights"] = dict(zip(("text", "image"), WEIGHTS))
        for unit in bootstrap:
            bootstrap[unit]["score"] = _intervals(weighted(draws[unit]))
        wins = bootstrap["document"]["score"]["strict_win_fraction"]
        report["comparison"] = {"unit": "document", "threshold": WIN_THRESHOLD, "result": next(
            (arm for arm in ARMS if wins[arm] >= WIN_THRESHOLD), "comparable")}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "labels", "base", "candidate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    args = parser.parse_args(argv)
    try:
        report = compare(args.input, args.labels, args.base, args.candidate, args.samples)
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with args.out.open("x", encoding="utf-8") as out:
            out.write(payload + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
