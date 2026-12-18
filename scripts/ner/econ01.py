"""ECON-01: exhaustive exact-source coverage from saved oracle aggregates only."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[2] / "experiments" / "ner"


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    oracle = BASE / "oracle-union"
    metrics = json.loads((oracle / "metrics.json").read_text(encoding="utf-8"))
    sources = metrics["groups"]["all"]
    if len(sources) != 14 or len(set(sources)) != 14:
        raise ValueError("groups.all must contain exactly 14 distinct sources")
    source_bits = {name: 1 << i for i, name in enumerate(sources)}
    # Для каждого эталонного фрагмента фиксируем источники точного совпадения битовой маской.
    source_coverage = [0] * len(sources)
    class_coverage = Counter()
    gold_by_class = Counter()
    gold = 0
    with (oracle / "cases.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            case = json.loads(line)
            label = case["span"][2]
            entity_bit = 1 << gold
            gold += 1
            gold_by_class[label] += 1
            class_coverage[label] |= entity_bit
            exact_sources = set(case["exact_sources"])
            unknown = exact_sources - source_bits.keys()
            if unknown:
                raise ValueError(f"Unknown exact_sources: {sorted(unknown)}")
            for i, source in enumerate(sources):
                if source in exact_sources:
                    source_coverage[i] |= entity_bit
    if gold != metrics["gold"] or not gold:
        raise ValueError("cases.jsonl must contain all gold spans from metrics.json")

    labels = sorted(gold_by_class)
    subset_count = 1 << len(sources)
    coverage = [0] * subset_count
    values = []
    # Перебираем все подмножества; покрытие строится объединением масок источников.
    for mask in range(subset_count):
        if mask:
            bit = mask & -mask
            coverage[mask] = coverage[mask ^ bit] | source_coverage[bit.bit_length() - 1]
        hits = {
            label: (coverage[mask] & class_coverage[label]).bit_count()
            for label in labels
        }
        values.append(
            {
                "mask": mask,
                "sources": [source for source, bit in source_bits.items() if mask & bit],
                "size": mask.bit_count(),
                "exact_count": coverage[mask].bit_count(),
                # Макро-полнота усредняет полноту по классам, а не по числу фрагментов.
                "macro_recall": mean(hits[label] / gold_by_class[label] for label in labels),
                "exact_by_class": hits,
            }
        )

    max_count = values[-1]["exact_count"]
    maximizing = [row["mask"] for row in values if row["exact_count"] == max_count]
    # Coverage is monotone, so checking each single-source removal is sufficient.
    minimal = [
        mask
        for mask in maximizing
        if all(
            values[mask ^ bit]["exact_count"] < max_count
            for bit in source_bits.values()
            if mask & bit
        )
    ]
    output = {
        "experiment": "ECON-01",
        "sha256": metrics["sha256"],
        "inputs": ["oracle-union/cases.jsonl", "oracle-union/metrics.json"],
        "sources": sources,
        "mask_encoding": "bit i selects sources[i]; values[mask] is that subset",
        "gold": gold,
        "gold_by_class": {label: gold_by_class[label] for label in labels},
        "subset_count": subset_count,
        "max_exact_count": max_count,
        "max_macro_recall": max(row["macro_recall"] for row in values),
        "max_count_masks": maximizing,
        "inclusion_minimal_max_count_masks": minimal,
        "minimum_max_count_size": min(mask.bit_count() for mask in maximizing),
        "values": values,
    }
    dest = BASE / "econ" / "01.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
