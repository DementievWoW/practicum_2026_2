"""Separate minimal pairs for ambiguous street words and address markers."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from challenge import run_model, score
from rule_hints import detect_evidence

PAIRS = (
    ("Мира", "В протоколе обсуждали условия мира."),
    ("Свободы", "На собрании говорили о ценности свободы."),
    ("Победы", "Команда ждёт победы в финале."),
    ("Весны", "Садовник ждёт весны."),
    ("Дружбы", "Они никогда не забывали о значении дружбы."),
    ("Согласия", "Не поступило письменного согласия."),
)
FRAMES = (
    "Курьер подтвердил адрес: {}, дом 7.",
    "В заявке фигурирует адрес «{}».",
    "Место встречи — {}; вход со двора.",
)


def rows():
    for n, (name, ordinary) in enumerate(PAIRS):
        for form in ("ул. ", "улица "):
            value = form + name
            for j, frame in enumerate(FRAMES):
                text = frame.format(value)
                start = text.index(value)
                yield {"id": f"positive-{n}-{form.strip()}-{j}", "text": text,
                       "entities": [{"start": start, "end": start + len(value), "type": "УЛИЦА"}],
                       "language": "ru", "slice": "street"}
        yield {"id": f"negative-{n}", "text": ordinary, "entities": [],
               "language": "ru", "slice": "ordinary_word"}
    for name, text in (
        ("Мира", "Собеседница представилась: Мира."),
        ("Весна", "Гостья сказала, что её зовут Весна."),
    ):
        start = text.index(name)
        yield {"id": f"person-{name}", "text": text,
               "entities": [{"start": start, "end": start + len(name), "type": "ИМЯ"}],
               "language": "ru", "slice": "person"}


def street_errors(samples, model_spans):
    counts = Counter()
    details = []
    for row in samples:
        if row["slice"] != "street":
            continue
        gold, = row["entities"]
        start, end = gold["start"], gold["end"]
        pred = model_spans[row["id"]]
        overlaps = sorted((a, b, label) for a, b, label in pred if a < end and start < b)
        name_start = row["text"].index(" ", start, end) + 1
        if (start, end, "УЛИЦА") in pred:
            kind = "exact"
        elif (name_start, end, "УЛИЦА") in pred:
            kind = "name_without_prefix"
        elif (start, end, "УЛИЦА") not in pred and any(a == start and b == end for a, b, _ in overlaps):
            kind = "exact_bounds_wrong_type"
        elif any(label == "УЛИЦА" for _, _, label in overlaps):
            kind = "other_boundary_error"
        elif overlaps:
            kind = "wrong_type_and_boundary"
        else:
            kind = "no_overlap"
        counts[kind] += 1
        details.append({
            "id": row["id"], "text": row["text"],
            "gold": row["text"][start:end], "category": kind,
            "predictions": [{"start": a, "end": b, "type": label, "value": row["text"][a:b]}
                            for a, b, label in sorted(pred)],
        })
    assert sum(counts.values()) == len(details)
    return {"counts": counts, "details": details}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--hinted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare-batched", action="store_true")
    parser.add_argument("--errors", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    samples = list(rows())
    rule_spans = {r["id"]: {(c.start, c.end, c.type) for c in detect_evidence(r["text"])
                             if c.source == "street.marker"} for r in samples}
    assert all(not rule_spans[r["id"]] for r in samples if r["slice"] != "street")
    results = {"street_rule": score(samples, rule_spans)}
    diagnostics = {}
    for name, checkpoint in (("typed", args.baseline), ("evidence", args.hinted)):
        predictions = run_model(samples, checkpoint, 96, batch_size=1)
        results[name] = score(samples, predictions)
        if args.compare_batched:
            original = run_model(samples, checkpoint, 96, batch_size=32)
            differing = [row["id"] for row in samples if predictions[row["id"]] != original[row["id"]]]
            print(f"{name}: {len(differing)} of {len(samples)} predictions differ")
            diagnostics[name] = {"batch_differences": differing}
        if args.errors:
            diagnostics.setdefault(name, {}).update(street_errors(samples, predictions))
    if args.errors:
        args.errors.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n")
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
