"""Paired CPU timing and exact prediction checks for compact CRF and hybrid."""

import json
import statistics
from pathlib import Path

import numpy as np
import pii_rules
import torch
from corpus import LABELS
from lex_run import Lex, benchmark, encode, examples, infer, metrics, tcn


def compact(model):
    weights = (
        model.emission.weight.detach()
        .numpy()
        .reshape(-1, 8192, len(LABELS) * 2 + 1)
        .copy()
    )
    weights[:, 0] = 0
    # Keep only rows changed by training. Features with unseen IDs contribute zero.
    table = [
        {int(i): column[i].copy() for i in np.flatnonzero(column.any(axis=1))}
        for column in weights
    ]
    tr = model.transitions.detach().numpy().copy()
    bias = model.bias.detach().numpy().copy()
    indices = np.arange(len(bias))

    def predict(text):
        offsets, features, _ = encode(text, 6)
        z = np.zeros((len(offsets), len(bias)), dtype=np.float32)
        for row, ids in zip(z, features, strict=True):
            for col, i in zip(table, ids, strict=True):
                if i and (v := col.get(i)) is not None:
                    row += v
        z += bias
        score = z[0]
        back = []
        for row in z[1:]:
            paths = score[:, None] + tr
            previous = paths.argmax(0)
            score = paths[previous, indices] + row
            back.append(previous)
        tags = [int(score.argmax())]
        for previous in reversed(back):
            tags.append(int(previous[tags[-1]]))
        return {
            (offsets[a][0], offsets[b - 1][1], LABELS[k])
            for a, b, k in tcn.spans(tags[::-1])
        }

    return predict, sum(map(len, table))


def main():
    torch.set_num_threads(1)
    root = Path("experiments/ner")
    out = root / "lex-pilot"
    rows = {
        k: list(
            map(json.loads, (root / "lex-data" / f"{k}.jsonl").read_text().splitlines())
        )
        for k in ("dev", "transfer")
    }
    rows["external"] = list(
        map(json.loads, (root / "lex-audit/external.jsonl").read_text().splitlines())
    )

    def rules(text):
        return {
            (c.start, c.end, c.type) for c in pii_rules.select(pii_rules.scan(text))
        }

    models = {"rules": rules}
    for i in (0, 7, 8, 9, 10, 11, 12, 13, 14):
        src = {12: 11, 14: 10}.get(i, i)
        m = Lex(src) if i else tcn.TCN(96)
        m.load_state_dict(
            torch.load(out / f"E{src}.pt", map_location="cpu", weights_only=True)[
                "weights"
            ]
        )
        m.eval()
        if i == 12:
            m.exp = 12
        if i == 14:
            m = torch.ao.quantization.quantize_dynamic(
                m, {torch.nn.Linear}, dtype=torch.qint8
            )

        def predict(text, model=m, stage=i):
            return infer(model, list(examples([{"text": text}], stage)))[0]

        models[f"E{i}"] = predict
        if i == 8:
            fast, size = compact(m)

    def hybrid(text):
        fixed = rules(text)
        return fixed | {
            (a, b, k)
            for a, b, k in fast(text)
            if not any(a < y and b > x for x, y, _ in fixed)
        }

    models.update(compact=fast, hybrid=hybrid)
    result = {"nonzero_rows": size, "scores": {}, "timing": {}}
    for split, rs in rows.items():
        preds = [fast(r["text"]) for r in rs]
        diffs = sum(
            p != models["E8"](r["text"]) for p, r in zip(preds, rs, strict=True)
        )
        result["scores"][split] = {
            "diffs": diffs,
            "compact": metrics(rs, preds),
            "hybrid": metrics(rs, [hybrid(r["text"]) for r in rs]),
        }
    order = list(models)
    for run in range(5):
        for key in order:
            result["timing"].setdefault(key, []).append(
                benchmark(models[key], rows["dev"])
            )
        order = order[5:] + order[:5]
    for key, records in result["timing"].items():
        print(
            key,
            round(statistics.median(r["docs_s"] for r in records)),
            round(statistics.median(r["p50_ms"] for r in records), 3),
        )
    (out / "speed.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
