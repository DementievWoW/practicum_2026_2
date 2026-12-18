"""Run the 80k NONE experiment. Train first, then evaluate fixed checkpoints."""

import argparse
import json
import time
from collections import Counter
from statistics import mean

import none_heads
import none_targets
import scraber80 as s
import torch
from torch.nn import functional as F

OUT = s.OUT.parent / "none-test"
BASE = s.OUT / "80000/model.pt"
LABELS, ALL = s.inventory()
TYPES = list(LABELS) + sorted(ALL - set(LABELS))
INDEX = {t: i for i, t in enumerate(TYPES)}
HASHER = s.hasher(65536)
MODES = ("flat", "heads", "offset")


def matrix(features):
    return HASHER.transform(dict(sorted(f.items())) for f in features)


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def training_batches(docs, foundation):
    with s.STRICT.open("rb") as src:
        for offset in docs.offsets:
            src.seek(offset)
            row = json.loads(src.readline())
            for f, k, ds, de, q in none_targets.samples(row, foundation):
                yield f, INDEX[k] if k else -1, ds, de, q


def fit(foundation, device):
    original = s.load(BASE).metadata["inputs"]["train"]
    docs = s.Documents(s.STRICT, LABELS, ALL, size=80000, expected=81959)
    if docs.manifest != original:
        raise ValueError("Different source or sample")
    torch.manual_seed(17)
    flat = torch.nn.EmbeddingBag(
        65536, 71, mode="sum", include_last_offset=True, device=device
    )
    torch.nn.init.zeros_(flat.weight)
    bias = torch.nn.Parameter(torch.zeros(71, device=device))
    heads = none_heads.HeadModel().to(device)
    optimizer = torch.optim.AdamW([flat.weight, bias, *heads.parameters()], lr=0.01)
    counts = Counter()
    blocks = []
    for batch in s.batches(training_batches(docs, foundation), 512):
        f, k, a, b, q = zip(*batch, strict=True)
        counts.update(
            "negative" if t < 0 else "near" if x or y else "exact"
            for t, x, y in zip(k, a, b, strict=True)
        )
        blocks.append(
            (matrix(f), *[torch.tensor(v, device=device) for v in (k, a, b, q)])
        )
    if counts["exact"] != 197964 or not counts["negative"]:
        raise ValueError(counts)
    print(counts, flush=True)
    history = []
    for epoch in range(3):
        total = torch.zeros(2, device=device)
        for j in torch.randperm(len(blocks)).tolist():
            mat, k, a, b, q = blocks[j]
            keep = (a == 0) & (b == 0)
            optimizer.zero_grad(set_to_none=True)
            z = s.logits(flat.weight, bias, mat, device)
            l1 = F.cross_entropy(z[keep], k[keep] + 1)
            l2 = none_heads.loss(heads(mat), k, a, b, q)
            (l1 + l2).backward()
            optimizer.step()
            total += torch.stack([l1, l2]).detach()
        history.append((total / len(blocks)).tolist())
        print(epoch + 1, history[-1], flush=True)
    return {
        "flat": flat.weight.detach().cpu(),
        "bias": bias.detach().cpu(),
        "heads": heads.cpu().state_dict(),
        "train": original["selected_sha256"],
        "loss": history,
        "counts": dict(counts),
        "types": TYPES,
        "source": s.file_hash(BASE),
        "calibration": s.file_hash(s.DATA / "calibration.jsonl"),
    }


def predictor(checkpoint, foundation):
    model = none_heads.HeadModel().eval()
    model.load_state_dict(checkpoint["heads"])

    @torch.inference_mode()
    def scores(text, mode):
        pool = foundation.propose(text)
        intervals = sorted(pool)
        if not intervals:
            return {}
        mat = matrix(s.s.features(text, ab, pool) for ab in intervals)
        if mode == "flat":
            p = s.logits(checkpoint["flat"], checkpoint["bias"], mat, "cpu").softmax(
                -1
            )[:, 1:]
        else:
            entity, kind, start, end, quality = model(mat)
            p = kind.softmax(-1) * (entity.sigmoid() * quality.sigmoid())[:, None]
            if mode == "offset":
                intervals = [
                    (a + da - 2, b + db - 2)
                    for (a, b), da, db in zip(
                        intervals,
                        start.argmax(-1).tolist(),
                        end.argmax(-1).tolist(),
                        strict=True,
                    )
                ]
        out = {}
        for (a, b), v, k in zip(
            intervals, *[t.tolist() for t in p.max(-1)], strict=True
        ):
            if 0 <= a < b <= len(text):
                key = a, b, TYPES[k]
                out[key] = max(out.get(key, 0), v)
        return out

    return scores


def calibrate(scores, mode):
    meters = {t: s.Metrics(LABELS) for t in s.GRID}
    for r in rows(s.DATA / "calibration.jsonl"):
        proposals = {k: v for k, v in scores(r["text"], mode).items() if k[2] in LABELS}
        for t, m in meters.items():
            m.add(r, s.s.wis(proposals, t))

    def utility(t):
        m = meters[t].report()
        return m["Q"] - 0.05 * m["FP"] / m["documents"], m["exact_f1"], t

    return max(meters, key=utility)


def evaluate(checkpoint, foundation):
    original = s.load(BASE)
    scores = predictor(checkpoint, foundation)
    hashes = set(original.metadata["inputs"]["train"]["normalized_text_hashes"])
    hashes.update(s.text_hash(r["text"]) for r in rows(s.DATA / "calibration.jsonl"))
    result = {
        "thresholds": checkpoint["thresholds"],
        "counts": checkpoint["counts"],
        "loss": checkpoint["loss"],
    }
    for split, path in [
        ("diagnostic", s.OUT / "holdout.jsonl"),
        ("probe", OUT / "probe.jsonl"),
    ]:
        docs = rows(path)
        current = {s.text_hash(r["text"]) for r in docs}
        if hashes & current or len(current) != len(docs):
            raise ValueError("Overlap in " + split)
        hashes.update(current)
        result[split] = {"sha256": s.file_hash(path)}
        for mode in ("rules", "retype", "combined", *MODES):
            times = []
            m51 = s.Metrics(LABELS)
            m70 = s.Metrics(TYPES)
            for r in docs:
                start = time.perf_counter()
                if mode in MODES:
                    p = scores(r["text"], mode)
                    t = checkpoint["thresholds"][mode]
                    official = s.s.wis(
                        {k: v for k, v in p.items() if k[2] in LABELS}, t
                    )
                else:
                    official = original.predict(r["text"], mode)
                times.append(1000 * (time.perf_counter() - start))
                m51.add(s.project(r, LABELS, ALL), official)
                if split == "probe" and mode in MODES:
                    m70.add(r, s.s.wis(p, t))
            entry = {"51": m51.report(), "ms": mean(times)}
            if split == "probe" and mode in MODES:
                entry["70"] = m70.report()
            result[split][mode] = entry
            print(
                split,
                mode,
                round(entry["51"]["Q"], 4),
                entry["51"]["empty_fp"],
                round(entry["ms"], 3),
            )
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    foundation = s.Foundation()
    path = OUT / "model.pt"
    if args.final:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if (
            ckpt["types"] != TYPES
            or ckpt["source"] != s.file_hash(BASE)
            or ckpt["calibration"] != s.file_hash(s.DATA / "calibration.jsonl")
        ):
            raise ValueError("Frozen model mismatch")
        evaluate(ckpt, foundation)
    else:
        if path.exists():
            raise FileExistsError(path)
        ckpt = fit(foundation, args.device)
        scores = predictor(ckpt, foundation)
        ts = {k: calibrate(scores, k) for k in ("flat", "heads")}
        ts["offset"] = ts["heads"]
        ckpt["thresholds"] = ts
        torch.save(ckpt, path)
        print(ts)
