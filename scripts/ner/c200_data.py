"""Pin the local 70-label corpus, grouping complete template families for cross-fitting."""

import hashlib
import json
import re
from collections import Counter

from full_train_data import normalized
from rush_engine import BASE, E8_HASH, file_hash

OUT = BASE / "ml_scraber/c200"


def rows(path):
    with path.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def key(text):
    return normalized(re.sub(r"(?i)train[-_]\d+", "", text))


def group(row):
    if row.get("family_id"):
        return str(row["family_id"])
    t = row["text"]
    for e in sorted(row["entities"], key=lambda x: -x["start"]):
        t = t[: e["start"]] + "<>" + t[e["end"] :]
    return key(re.sub(r"\d+", "#", t))


def main():
    labels = list(json.loads((BASE / "dual-v3/labels.json").read_text()).values())
    frozen = BASE / "ml_scraber/full/data/train.jsonl"
    if (
        file_hash(frozen)
        != "bfccd804b899de79b5b0006ed62ad300607d5fe95bbd913bc2d10f9f467b5902"
    ):
        raise ValueError("Unverified base")
    pilot = BASE / "lex-data/train.jsonl"
    if (
        file_hash(pilot)
        != "05c05a1af856fbfd058d1b43ef6d2171644f9c8c7dc21e29628a663e4eaf248a"
        or file_hash(BASE / "lex-pilot/E8.pt") != E8_HASH
    ):
        raise ValueError("Unverified E8")
    checks = [
        pilot,
        BASE / "cycle/data/dev.jsonl",
        BASE / "cycle/data/holdout.jsonl",
        BASE / "hard-c4/experiment/held.jsonl",
    ]
    checks.extend(OUT / f"{name}.jsonl" for name in ("cal", "dev", "blind"))
    excluded = set()
    families = set()
    for path in checks:
        for r in rows(path):
            excluded.add(key(r["text"]))
            if r.get("family_id"):
                families.add(str(r["family_id"]))
    inputs = {
        "base": frozen,
        **{n: OUT / f"{n}.jsonl" for n in ("people", "fin", "work", "extra")},
    }
    sources, counts, folds, skipped, langs = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    ids = set()
    seen = {}
    grouped = {}
    tmp = OUT / "train.tmp"
    with tmp.open("w") as stream:
        for name, path in inputs.items():
            for r in rows(path):
                if name != "base":
                    r["id"] = "c200:" + str(r["id"])
                text = r["text"]
                signature = key(text)
                family = group(r)
                if signature in excluded or str(r.get("family_id", "")) in families:
                    skipped[name + ":control"] += 1
                    continue
                end = 0
                spans = []
                for e in sorted(r["entities"], key=lambda x: x["start"]):
                    a, b, k = e["start"], e["end"], e["type"]
                    if not end <= a < b <= len(text) or k not in labels:
                        raise ValueError((name, r["id"], k))
                    spans.append((k, key(text[a:b]), len(key(text[:a]))))
                    end = b
                if signature in seen:
                    if seen[signature] != spans:
                        raise ValueError(("conflict", name, r["id"]))
                    skipped[name + ":duplicate"] += 1
                    continue
                seen[signature] = spans
                if r["id"] in ids:
                    raise ValueError(("duplicate ID", r["id"]))
                ids.add(r["id"])
                g = hashlib.sha256(family.encode()).hexdigest()
                fold = int(g[:8], 16) % 2
                grouped[g] = fold
                sources[name] += 1
                folds[fold] += 1
                counts.update(e["type"] for e in r["entities"])
                langs[r.get("language", "unknown")] += 1
                stream.write(
                    json.dumps({**r, "group_hash": g, "fold": fold}, ensure_ascii=False)
                    + "\n"
                )
    if len(seen) < 200000 or set(counts) != set(labels):
        raise ValueError((len(seen), skipped, set(labels) - set(counts)))
    manifest = {
        "documents": len(seen),
        "sources": sources,
        "excluded": skipped,
        "folds": folds,
        "languages": langs,
        "groups": len(grouped),
        "labels": labels,
        "spans": counts,
        "train_sha": file_hash(tmp),
        "inputs": {
            str(p.relative_to(BASE)): file_hash(p) for p in [*checks, *inputs.values()]
        },
    }
    dest = OUT / "manifest.json"
    if (
        dest.exists()
        and json.loads(dest.read_text())["train_sha"] != manifest["train_sha"]
    ):
        raise ValueError("Training corpus changed")
    tmp.replace(OUT / "train.jsonl")
    dest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(len(seen), sources, skipped, folds, langs, len(grouped), counts.total())


if __name__ == "__main__":
    main()
