"""Recount coverage, metrics and common failures in the frozen result."""
from collections import Counter
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "luna"


def links(rows):
    result = Counter()
    for (kind, label, value), number in rows:
        assert type(number) is int and number > 0
        result[(kind, tuple(label), tuple(value))] += number
    return result


def total(records, method):
    counts = Counter()
    for row in records:
        stats = row[method]
        counts.update({key: stats[key] for key in ("tp", "fp", "fn", "empty")})
        for key in ("gained", "lost", "new_fp", "gone_fp", "note_assignments"):
            counts[key] += links(stats[key]).total()
        assert links(stats["fp_list"]).total() == stats["fp"]
        assert links(stats["fn_list"]).total() == stats["fn"]
    return dict(counts)


def normalized_box(box, angle, width, height):
    x, y, right, bottom = box
    if angle == 90:
        return (y, height - right, bottom, height - x)
    if angle == 180:
        return (width - right, height - bottom, width - x, height - y)
    if angle == 270:
        return (width - bottom, x, width - y, right)
    assert angle == 0
    return tuple(box)


def signature(page, normalized=False):
    width, height = page["size"]
    angle = page["angle"] % 360
    if normalized:
        words = [(word, normalized_box(box, angle, width, height))
                 for word, box in page["physical"]]
        size = (width, height)
    else:
        words = [(word, tuple(box)) for word, box in page["physical"]]
        size = (height, width) if angle % 180 else (width, height)
    return (size, tuple(sorted(words)))


def common_misses(result):
    intersection = None
    for metrics in result.values():
        misses = links(metrics["fn_list"])
        intersection = misses if intersection is None else intersection & misses
    return intersection.total()


def main():
    dataset = json.loads((SOURCE / "inputs.json").read_text())
    metrics = json.loads((SOURCE / "metrics.json").read_text())
    singles = dataset["singles"]
    clean = [row["clean"] for row in singles]
    probes = [row["probe"] for row in singles]
    states = [state for pair in dataset["pairs"] for state in pair["states"]]
    joint = [pair["states"][3] for pair in dataset["pairs"]]
    single_records = metrics["singles"]
    clean_records = metrics["clean"]
    state_records = [state for pair in metrics["pairs"] for state in pair["states"]]
    joint_records = [pair["states"][3] for pair in metrics["pairs"]]
    assert len(probes) == len(single_records) == len(clean) == len(clean_records) == 50
    assert len(states) == len(state_records) == 60 and len(joint) == len(joint_records) == 15
    methods = sorted(single_records[0])
    assert len(methods) == 7
    for inputs, records in ((probes, single_records), (clean, clean_records), (states, state_records)):
        for page, row in zip(inputs, records):
            assert all(v["tp"] + v["fn"] == len(page["gold"]) for v in row.values())
    grouped = {}
    for trial, result in zip(singles, single_records):
        factor = trial["factor"]
        grouped.setdefault(factor, []).append(result)
    totals = {m: {"singles": total(single_records, m),
                  "joint_AB": total(joint_records, m),
                  "all_pair_states": total(state_records, m)}
              for m in methods}
    new_errors = []
    for trial, record in zip(dataset["pairs"], metrics["pairs"]):
        for m in methods:
            a = record["states"]
            assert record["interaction"][m] == sum(a[3][m][k] - a[1][m][k] -
                                                    a[2][m][k] + a[0][m][k]
                                                    for k in ("fp", "fn"))
            if a[3][m]["new_fp"]:
                new_errors.append({"factors": trial["factors"], "method": m,
                                   "new_FP": a[3][m]["new_fp"]})
    coverage = {}
    for name, pages in (("singles", probes), ("clean", clean), ("pair_states", states), ("joint_AB", joint)):
        coverage[name] = {"records": len(pages),
                          "physical": len({signature(p) for p in pages}),
                          "normalized": len({signature(p, normalized=True) for p in pages})}
    assert coverage["singles"]["physical"] == 50
    assert coverage["singles"]["normalized"] == 46
    assert coverage["joint_AB"]["physical"] == 15
    return {"coverage": coverage, "gold_single": sum(len(p["gold"]) for p in probes),
            "stored_method_results": (len(probes) + len(clean) + len(states)) * len(methods),
            "totals": totals, "common_misses_by_factor": {k: sum(map(common_misses, rows))
                                                            for k, rows in grouped.items()},
            "new_false_joint": new_errors}


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, sort_keys=True, indent=2))
