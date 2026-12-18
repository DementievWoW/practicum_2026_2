"""Train the width-48 donor or a wider TCN with the reaserch Muon implementation."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn

from corpus import LABELS
from tcn import TCN, collate, spans
import rule_hints


def batch(rows, device, use_rule_hints=False, *, typed_hints=False, evidence=False, hint_rng=None,
          document_drop=0.0, candidate_drop=0.0):
    texts = [row["text"] for row in rows]
    chars, features, tokens, count = collate(texts)
    targets = torch.full_like(chars, -100)
    for i, row in enumerate(rows):
        targets[i, :len(row["text"])] = 0
        for span in row["entities"]:
            first = 1 + 2 * LABELS.index(span["type"])
            targets[i, span["start"]] = first
            targets[i, span["start"] + 1:span["end"]] = first + 1
    inputs = (chars.to(device), features.to(device), tokens.to(device), count)
    if typed_hints:
        documents = []
        for text in texts:
            hints = []
            if hint_rng is None or hint_rng.random() >= document_drop:
                hints = (rule_hints.detect_evidence if evidence else rule_hints.detect)(text)
                if candidate_drop:
                    hints = [hint for hint in hints if hint_rng.random() >= candidate_drop]
            documents.append((text, hints))
        inputs += (rule_hints.rasterize(documents, chars.shape[1], evidence=evidence).to(device),)
    elif use_rule_hints:
        inputs += (rule_hints.encode(texts, chars.shape[1]).to(device),)
    return inputs, targets.to(device)


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    counts = defaultdict(Counter)
    for (inputs, targets), rows in batches:
        predicted = model(*inputs).argmax(-1).cpu().tolist()
        for row, pred, truth in zip(rows, predicted, targets.cpu().tolist(), strict=True):
            length = len(row["text"])
            out, gold = spans(pred[:length]), spans(truth[:length])
            totals = counts[row["language"]]
            totals.update(tp=len(out & gold), fp=len(out - gold), fn=len(gold - out))
    return {lang: 2 * c["tp"] / max(1, 2 * c["tp"] + c["fp"] + c["fn"])
            for lang, c in counts.items()}


def make_optimizers(model, width, scale, adam_only):
    matrices = {layer.weight for layer in model.pointwise}
    output = model.head[0].weight
    ordinary = [parameter for parameter in model.parameters()
                if parameter is not output and (adam_only or parameter not in matrices)]
    groups = [{"params": ordinary, "lr": 0.001 * scale},
              {"params": [output], "lr": 0.001 * scale * 48 / width}]
    optimizers = [torch.optim.AdamW(groups, betas=(0.9, 0.95))]
    if not adam_only:
        from src.training.optimizer import Muon

        optimizers.append(Muon([layer.weight for layer in model.pointwise], lr=0.01 * scale))
    return optimizers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, choices=(48, 96, 192, 384), default=48)
    parser.add_argument("--scale", type=float, default=1)
    hint_mode = parser.add_mutually_exclusive_group()
    hint_mode.add_argument("--rule-hints", action="store_true", help="Original occupancy-only hints")
    hint_mode.add_argument("--typed-hints", action="store_true", help="Typed occupancy and boundary hints")
    parser.add_argument("--hint-evidence", action="store_true")
    parser.add_argument("--hint-document-drop", type=float, default=0.0)
    parser.add_argument("--hint-candidate-drop", type=float, default=0.0)
    parser.add_argument("--adam-only", action="store_true")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-limit", type=int)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    drops = (args.hint_document_drop, args.hint_candidate_drop)
    if any(not 0 <= value <= 1 for value in drops):
        parser.error("Hint dropout probabilities must be in [0, 1]")
    if (any(drops) or args.hint_evidence) and not args.typed_hints:
        parser.error("Evidence channels and configurable dropout require --typed-hints")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    hint_rng = random.Random(args.seed + 1)

    def load(split):
        return [json.loads(line) for line in (args.data / f"{split}.jsonl").read_text().splitlines()]

    train, dev = load("train"), load("dev")[:args.dev_limit]
    dev_batches = [(batch(rows, "cpu", args.rule_hints, typed_hints=args.typed_hints, evidence=args.hint_evidence), rows)
                   for index in range(0, len(dev), args.batch_size)
                   if (rows := dev[index:index + args.batch_size])]
    model = TCN(args.width)
    if args.rule_hints:
        model.enable_rule_hints(len(rule_hints.CHANNELS))
    model.to(args.device)
    with torch.no_grad():
        # The width-dependent context slice uses a readout scale; the local input stays fixed.
        readout = model.head[0].weight
        readout[:, :48].normal_(std=1 / math.sqrt(96))
        readout[:, 48:].normal_(std=1 / math.sqrt(96) * 48 / args.width)
    if args.typed_hints:
        # Keep shared initial weights identical to the text-only control.
        model.enable_rule_hints(3 * len(rule_hints.TYPED_CLASSES) +
                                (len(rule_hints.EVIDENCE_KEYS) if args.hint_evidence else 0))
        model.rule_projection.to(args.device)
    opts = make_optimizers(model, args.width, args.scale, args.adam_only)
    group_rates = [[group["lr"] for group in opt.param_groups] for opt in opts]
    config = vars(args) | {"torch": str(torch.__version__), "base_group_rates": group_rates}
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2))
    rng.shuffle(train)
    cursor, best, reference, stale = 0, -1, -1, 0
    interval = max(1, math.ceil(len(train) / args.batch_size / 2))
    measure_start = None
    for step in range(1, args.steps + 1):
        if cursor >= len(train):
            cursor = 0
            rng.shuffle(train)
        rows = train[cursor:cursor + args.batch_size]
        cursor += len(rows)
        inputs, tags = batch(rows, args.device, args.rule_hints, typed_hints=args.typed_hints,
                             evidence=args.hint_evidence, hint_rng=hint_rng, document_drop=args.hint_document_drop,
                             candidate_drop=args.hint_candidate_drop)
        if args.rule_hints:
            hints = inputs[-1]
            keep = torch.rand(hints.shape[0], 1, 1, device=hints.device) >= 0.15
            inputs = (*inputs[:-1], hints * keep)
        model.train()
        for opt, rates in zip(opts, group_rates, strict=True):
            opt.zero_grad(set_to_none=True)
            for group, rate in zip(opt.param_groups, rates, strict=True):
                group["lr"] = rate * min(1, step / max(1, args.warmup))
        loss = nn.functional.cross_entropy(model(*inputs).transpose(1, 2), tags)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        for opt in opts:
            opt.step()
        if step == 20 or step == 120:
            if torch.device(args.device).type == "cuda":
                torch.cuda.synchronize()
            if step == 20:
                measure_start = time.perf_counter()
            elif measure_start is not None:
                timing = {"steps": 100, "seconds": time.perf_counter() - measure_start}
                timing["steps_per_second"] = 100 / timing["seconds"]
                (args.out / "timing.json").write_text(json.dumps(timing, indent=2))
        if step % interval and step != args.steps:
            continue

        def on_device():
            for (inputs, targets), _ in dev_batches:
                yield tuple(x.to(args.device) if isinstance(x, torch.Tensor) else x for x in inputs), targets

        metrics = evaluate(model, zip(on_device(), (rows for _, rows in dev_batches), strict=True))
        score = 0.8 * metrics["ru"] + 0.2 * metrics["en"]
        record = {"step": step, "loss": loss.item(), "dev_span_f1": metrics, "selection": score}
        with (args.out / "curve.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(record, flush=True)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "optimizers": [opt.state_dict() for opt in opts],
                        "step": step, "metrics": record}, args.out / "best.pt")
        if step >= args.warmup:
            if score >= reference + 0.001:
                reference, stale = score, 0
            else:
                stale += 1
                if stale >= 5:
                    break


if __name__ == "__main__":
    main()
