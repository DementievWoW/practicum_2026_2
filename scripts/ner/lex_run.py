"""LexTCN pilot. Train on local synthetic data only; benchmark checkpoints on CPU."""

import argparse
import hashlib
import json
import platform
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

import tcn
import torch
from corpus import LABELS
from lex_features import DIM, encode
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

TAGS = 2 * len(LABELS) + 1
SPLITS = ("train", "dev", "transfer")


def examples(rows, exp):
    for row in rows:
        text = row["text"]
        if exp == 0:
            offsets = [(i, i + 1) for i in range(len(text))]
            inputs = (text,)
        else:
            offsets, ids, chars = encode(text, min(6, exp), cache=exp != 11)
            inputs = torch.tensor(ids), torch.tensor(chars)
        gold = [0] * len(offsets)
        for e in row.get("entities", []):
            inside = False
            for i, (a, b) in enumerate(offsets):
                if e["start"] < b and e["end"] > a:
                    if gold[i]:
                        raise ValueError("Nested supervision is not flat BIO")
                    gold[i] = 1 + 2 * LABELS.index(e["type"]) + int(inside)
                    inside = True
        yield offsets, inputs, torch.tensor(gold)


def batch(items, device):
    cols = list(zip(*(x[1] for x in items)))
    if isinstance(cols[0][0], str):
        inputs = tcn.collate(cols[0])
    else:
        inputs = [pad_sequence(c, batch_first=True) for c in cols]
    y = pad_sequence([x[2] for x in items], batch_first=True, padding_value=-100)
    return [v.to(device) if torch.is_tensor(v) else v for v in inputs], y.to(device)


class Lex(nn.Module):
    def __init__(self, exp):
        super().__init__()
        self.exp = exp
        if exp in (7, 8):
            # Sparse one-hot features, with separate namespaces for each column.
            self.register_buffer("base", torch.arange(DIM) * 8192)
            self.emission = nn.Embedding(8192 * DIM, TAGS)
            nn.init.zeros_(self.emission.weight)
            self.bias = nn.Parameter(torch.zeros(TAGS))
            if exp == 8:
                self.transitions = nn.Parameter(torch.zeros(TAGS, TAGS))
            return
        width = 32 if exp == 9 else 64
        self.table = nn.Embedding(8192, 4, padding_idx=0)
        if exp in (11, 12):
            self.char = nn.Embedding(1024, 12, padding_idx=0)
            self.cnn = nn.Conv1d(12, 16, 3, padding=1)
        self.first = nn.Linear(DIM * 4 + (16 if exp in (11, 12) else 0), width)
        self.convs = nn.ModuleList(
            nn.Conv1d(width, width, 3, padding=d, dilation=d, groups=width)
            for d in (1, 2, 4, 8)
        )
        self.mix = nn.ModuleList(nn.Linear(width, width) for _ in self.convs)
        self.out = nn.Linear(width, TAGS)

    def forward(self, ids, chars):
        if self.exp in (7, 8):
            return (self.emission(ids + self.base) * ids.ne(0).unsqueeze(-1)).sum(
                2
            ) + self.bias
        mask = ids.ne(0).any(-1, keepdim=True)
        x = self.table(ids).flatten(2)
        if self.exp in (11, 12):
            words = chars.flatten(0, 1)
            if self.exp == 12:
                words, inverse = torch.unique(words, dim=0, return_inverse=True)
            z = self.cnn(self.char(words).transpose(1, 2)).relu().amax(-1)
            if self.exp == 12:
                z = z[inverse]
            x = torch.cat((x, z.reshape(*ids.shape[:2], -1)), -1)
        x = self.first(x) * mask
        for conv, mix in zip(self.convs, self.mix):
            x = (x + mix(F.gelu(conv(x.transpose(1, 2)).transpose(1, 2)))) * mask
        return self.out(x)


def crf_loss(logits, y, transitions):
    mask = y.ge(0)
    tags = y.clamp_min(0)
    gold = (logits.gather(2, tags.unsqueeze(-1)).squeeze(-1) * mask).sum()
    gold += (transitions[tags[:, :-1], tags[:, 1:]] * mask[:, 1:]).sum()
    alpha = logits[:, 0]
    for i in range(1, y.size(1)):
        score = (alpha.unsqueeze(2) + transitions).logsumexp(1) + logits[:, i]
        alpha = torch.where(mask[:, i, None], score, alpha)
    return (alpha.logsumexp(1).sum() - gold) / mask.sum()


def decode(logits, offsets, transitions=None):
    if transitions is None:
        path = logits.argmax(-1).tolist()
    else:
        score = logits[0]
        back = []
        for emission in logits[1:]:
            score, indices = (score[:, None] + transitions).max(0)
            score += emission
            back.append(indices)
        path = [int(score.argmax())]
        for ix in reversed(back):
            path.append(int(ix[path[-1]]))
        path.reverse()
    return {
        (offsets[a][0], offsets[b - 1][1], LABELS[k]) for a, b, k in tcn.spans(path)
    }


def metrics(rows, predictions, labels=LABELS):
    from scipy.optimize import linear_sum_assignment

    counts = defaultdict(lambda: [0, 0, 0])
    overlaps = defaultdict(float)
    empty = fp_docs = 0
    for r, pred in zip(rows, predictions, strict=True):
        scope = set(r.get("supervised", labels)) & set(labels)
        gold = {
            (e["start"], e["end"], e["type"])
            for e in r["entities"]
            if e["type"] in scope
        }
        pred = {e for e in pred if e[2] in scope}
        for k in {e[2] for e in pred} & {e[2] for e in gold}:
            a = sorted(e for e in pred if e[2] == k)
            b = sorted(e for e in gold if e[2] == k)
            # A matching pair always outweighs any improvement in total IoU.
            bonus = min(len(a), len(b)) + 1
            scores = []
            for x, y, _ in a:
                ious = [
                    max(0, min(y, v) - max(x, u)) / (max(y, v) - min(x, u))
                    for u, v, _ in b
                ]
                scores.append([bonus + r if r >= 0.5 else 0 for r in ious])
            ii, jj = linear_sum_assignment(scores, maximize=True)
            overlaps[k] += sum(max(0, scores[i][j] - bonus) for i, j in zip(ii, jj))
        if not gold:
            empty += 1
            fp_docs += bool(pred)
        for group, index in ((gold, 0), (pred, 1), (pred & gold, 2)):
            for _, _, k in group:
                counts[k][index] += 1

    def f1(g, p, t):
        return 2 * t / max(g + p, 1)

    return {
        "micro": f1(*(sum(c[i] for c in counts.values()) for i in range(3))),
        "recall": sum(c[2] for c in counts.values())
        / max(1, sum(c[0] for c in counts.values())),
        "macro": statistics.mean([f1(*c) for c in counts.values() if c[0]] or [0]),
        "q_supported": statistics.mean(
            [f1(g, p, overlaps[k]) for k, (g, p, _) in counts.items() if g] or [0]
        ),
        "counts_gold_pred_tp": dict(counts),
        "empty": empty,
        "empty_fp": fp_docs,
    }


@torch.inference_mode()
def infer(model, items):
    inputs, _ = batch(items, "cpu")
    logits = model(*inputs)
    return [
        decode(z[: len(os)], os, getattr(model, "transitions", None))
        for z, (os, _, _) in zip(logits, items, strict=True)
    ]


def train(args, exp, rows, teacher):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = (tcn.TCN(96) if exp == 0 else Lex(exp)).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.035 if exp in (7, 8) else 0.003)
    items = list(examples(rows, exp))
    order = list(range(len(items)))
    losses = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        rng.shuffle(order)
        total = 0
        for i in range(0, len(order), 64):
            ids = order[i : i + 64]
            inputs, y = batch([items[j] for j in ids], args.device)
            opt.zero_grad(set_to_none=True)
            z = model(*inputs)
            if exp == 8:
                loss = crf_loss(z, y, model.transitions)
            else:
                loss = F.cross_entropy(z.flatten(0, 1), y.flatten())
            if exp == 13:
                soft = pad_sequence([teacher[j] for j in ids], batch_first=True).to(
                    args.device
                )
                valid = y.ge(0)
                kd = (
                    F.kl_div(
                        (z[valid] / 2).log_softmax(-1),
                        (soft[valid] / 2).softmax(-1),
                        reduction="batchmean",
                    )
                    * 4
                )
                loss = 0.6 * loss + 0.4 * kd
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach()
        losses.append(float(total) / ((len(order) + 63) // 64))
        print(exp, epoch + 1, round(losses[-1], 5), flush=True)
    return {
        "weights": model.cpu().state_dict(),
        "seconds": time.perf_counter() - start,
        "losses": losses,
        "params": sum(p.numel() for p in model.parameters()),
    }


def benchmark(predict, rows):
    for row in rows[:8]:
        predict(row["text"])
    times = []
    for row in rows[:128]:
        start = time.perf_counter_ns()
        predict(row["text"])
        times.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "p50_ms": statistics.median(times),
        "p95_ms": sorted(times)[int(0.95 * len(times))],
        "docs_s": 1000 / statistics.mean(times),
        "n": len(times),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--data", type=Path, default=Path("experiments/ner/lex-data"))
    ap.add_argument("--out", type=Path, default=Path("experiments/ner/lex-pilot"))
    ap.add_argument("--external", type=Path)
    ap.add_argument("--teacher", type=Path)
    ap.add_argument("--runs", nargs="+", type=int, default=list(range(12)))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    paths = {s: args.data / (s + ".jsonl") for s in SPLITS}
    hashes = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in paths.items()}
    rows = {
        s: list(map(json.loads, p.read_text().splitlines())) for s, p in paths.items()
    }
    teacher = (
        torch.load(args.teacher, map_location="cpu", weights_only=True)
        if args.teacher
        else None
    )
    if args.mode == "train":
        for exp in args.runs:
            if exp in (12, 14):
                continue  # transformations of frozen checkpoints
            res = train(
                args, exp, rows["train"], teacher["train"] if exp == 13 else None
            )
            res.update(
                seed=args.seed,
                epochs=args.epochs,
                hashes=hashes,
                torch=str(torch.__version__),
                device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
            )
            torch.save(res, args.out / f"E{exp}.pt")
        return
    import pii_rules

    rows["train"] = rows["train"][:512]
    if args.external:
        rows["external"] = list(map(json.loads, args.external.read_text().splitlines()))

    def rules(text):
        return {
            (c.start, c.end, c.type) for c in pii_rules.select(pii_rules.scan(text))
        }

    results = {
        "cpu": platform.platform(),
        "torch": str(torch.__version__),
        "hashes": hashes,
    }
    results["rules"] = {
        s: metrics(rs, [rules(r["text"]) for r in rs]) for s, rs in rows.items()
    }
    results["rules"].update(benchmark(rules, rows["dev"]))
    if teacher:
        results["tiny2"] = {}
        for s in SPLITS:
            preds = [
                decode(z, encode(r["text"], 6)[0])
                for z, r in zip(teacher[s][: len(rows[s])], rows[s], strict=True)
            ]
            results["tiny2"][s] = metrics(rows[s], preds)
        import lex_teacher
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        checkpoint = args.teacher.parent / "checkpoint"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        bert = AutoModelForTokenClassification.from_pretrained(
            checkpoint, local_files_only=True
        ).eval()

        def teacher_predict(text):
            offsets = [m.span() for m in lex_teacher.TOKEN_RE.finditer(text)]
            scores = lex_teacher.predict(
                bert, [text], tokenizer, 512, 1, torch.device("cpu")
            )
            return decode(next(iter(scores)), offsets)

        results["tiny2"].update(benchmark(teacher_predict, rows["dev"]))
        if args.external:
            results["tiny2"]["external"] = metrics(
                rows["external"], [teacher_predict(r["text"]) for r in rows["external"]]
            )
        del bert
    for exp in args.runs:
        source = {12: 11, 14: 10}.get(exp, exp)
        checkpoint = torch.load(
            args.out / f"E{source}.pt", map_location="cpu", weights_only=True
        )
        assert checkpoint["hashes"] == hashes
        model = tcn.TCN(96) if exp == 0 else Lex(source)
        model.load_state_dict(checkpoint.pop("weights"))
        model.eval()
        if exp == 12:
            model.exp = 12
        if exp == 14:
            model = torch.ao.quantization.quantize_dynamic(
                model, {nn.Linear}, dtype=torch.qint8
            )

        def predict(text, model=model, exp=exp):
            return infer(model, list(examples([{"text": text}], exp)))[0]

        result = dict(checkpoint, **benchmark(predict, rows["dev"]))
        for split, rs in rows.items():
            preds = [predict(r["text"]) for r in rs]
            result[split] = metrics(rs, preds)
            result[split]["digest"] = hashlib.sha256(
                repr([sorted(p) for p in preds]).encode()
            ).hexdigest()
        results[f"E{exp}"] = result
        print(
            exp,
            round(result["docs_s"]),
            {k: round(result[k]["macro"], 3) for k in rows},
            flush=True,
        )
        (args.out / "metrics.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )


if __name__ == "__main__":
    main()
