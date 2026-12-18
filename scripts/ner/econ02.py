"""ECON-02: exact Shapley values from the ECON-01 subset table."""

import argparse
import json
from fractions import Fraction
from math import comb, lcm
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "experiments" / "ner" / "econ"


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    data = json.loads((BASE / "01.json").read_text(encoding="utf-8"))
    sources = data["sources"]
    n = len(sources)
    rows = data["values"]
    if n != 14 or len(set(sources)) != n or len(rows) != 1 << n:
        raise ValueError("Expected all 16384 subsets of 14 distinct sources")
    if any(row["mask"] != mask for mask, row in enumerate(rows)):
        raise ValueError("values must be indexed by subset mask")
    gold = data["gold_by_class"]
    if not gold or any(count <= 0 for count in gold.values()):
        raise ValueError("Expected positive gold counts for every supported class")

    # Scale macro recall to integers; only the final weighted sums use fractions.
    scale = lcm(*gold.values())
    denominator = scale * len(gold)
    class_weights = {label: scale // count for label, count in gold.items()}
    exact = [row["exact_count"] for row in rows]
    macro = [
        sum(row["exact_by_class"][label] * weight for label, weight in class_weights.items())
        for row in rows
    ]
    sizes = [mask.bit_count() for mask in range(1 << n)]
    # Вес учитывает все порядки добавления: усредняем предельный вклад по размеру коалиции.
    weights = [Fraction(1, n * comb(n - 1, size)) for size in range(n)]
    exact_shapley = []
    macro_shapley = []
    for i in range(n):
        bit = 1 << i
        exact_totals = [0] * n
        macro_totals = [0] * n
        for mask in range(1 << n):
            if mask & bit:
                continue
            # Разность значений до и после добавления источника — его предельный вклад.
            size = sizes[mask]
            exact_totals[size] += exact[mask | bit] - exact[mask]
            macro_totals[size] += macro[mask | bit] - macro[mask]
        exact_shapley.append(sum((total * weight for total, weight in zip(exact_totals, weights)), Fraction()))
        macro_shapley.append(
            sum((total * weight for total, weight in zip(macro_totals, weights)), Fraction())
            / denominator
        )

    efficiency = {}
    for name, shapley, values, divisor in [
        ("exact_count", exact_shapley, exact, 1),
        ("macro_recall", macro_shapley, macro, denominator),
    ]:
        total = sum(shapley, Fraction())
        expected = Fraction(values[-1] - values[0], divisor)
        if total != expected:
            raise ValueError(f"Shapley efficiency failed for {name}")
        efficiency[name] = {
            "empty": float(Fraction(values[0], divisor)),
            "full": float(Fraction(values[-1], divisor)),
            "shapley_sum": float(total),
            "shapley_sum_fraction": str(total),
            "full_minus_empty_fraction": str(expected),
            "residual_fraction": str(total - expected),
            "passed": True,
        }
    output = {
        "experiment": "ECON-02",
        "input": "01.json",
        "sha256": data["sha256"],
        "sources": sources,
        "subset_count": len(rows),
        "method": "Exact subset Shapley weights 1 / (n * C(n-1, |S|)); no sampling",
        "macro_recall_definition": "Mean exact recall over gold-supported classes",
        "shapley": {
            source: {
                "exact_count": float(exact_shapley[i]),
                "exact_count_fraction": str(exact_shapley[i]),
                "macro_recall": float(macro_shapley[i]),
                "macro_recall_fraction": str(macro_shapley[i]),
            }
            for i, source in enumerate(sources)
        },
        "efficiency": efficiency,
    }
    dest = BASE / "02.json"
    dest.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
