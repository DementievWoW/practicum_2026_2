"""Cross-check Sol24 spans, previous documents and near-duplicate template wording."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re

from cpu90_external_overlap import rows, values, digest, norm, BASE
from cpu90_sol24 import GROUPS, template_key, uid
from dual_label import LABELS


def grams(text):
    parts = template_key(text).split()
    if len(parts) < 3:
        return {tuple(parts)}
    return set(zip(parts, parts[1:], parts[2:]))


def near_duplicates(groups):
    # For similarity >= 17/20 a match can miss at most floor(3*n/20)
    # of a query's n items. Probe one more posting, then verify exactly.
    result = {}
    for a, b in combinations(groups, 2):
        posting = defaultdict(list)
        for i, bag in enumerate(groups[a]):
            for word in bag:
                posting[word].append(i)
        hits = 0
        for query in groups[b]:
            prefix = sorted(query, key=lambda x: (len(posting.get(x, ())), x))[:len(query)*3//20+1]
            candidates = {i for term in prefix for i in posting.get(term, ())}
            for i in candidates:
                doc = groups[a][i]
                hits += int(20*len(doc & query) >= 17*len(doc | query))
        result[f"{a}-{b}"] = hits
    return result


def check(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    texts, fields, all_ids, bags = {}, {}, set(), {}
    for split, authors in GROUPS.items():
        path = directory / (split+".jsonl")
        if digest(path) != manifest[split]["sha256"]:
            raise ValueError(f"{split} hash mismatch")
        t, f, templates = set(), set(), Counter()
        for r in rows(path):
            if r["id"] in all_ids or norm(r["text"]) in t:
                raise ValueError("Duplicate ID or document")
            all_ids.add(r["id"])
            t.add(norm(r["text"]))
            templates[r["template_id"]] += 1
            prev = 0
            for e in r["entities"]:
                if e["start"] < prev or e["type"] not in LABELS:
                    raise ValueError("Unsorted or invalid span")
                prev = e["end"]
            f.update(values(r))
        patterns = [p for a in authors for _, _, _, p in a.generate()]
        if templates != Counter({uid(template_key(p)): 2 for p in patterns}):
            raise ValueError("Unexpected template coverage")
        texts[split], fields[split], bags[split] = t, f, list(map(grams, patterns))
    cross = {}
    for a, b in combinations(texts, 2):
        cross[f"{a}-{b}"] = dict(texts=len(texts[a] & texts[b]), typed_values=len(fields[a] & fields[b]))
    refs = {}
    for name in ("c200/train", "cpu90-15/cross", "cpu90-16/unseen", "cpu90-20/reviewed", "cpu90-22/rewrite"):
        p = BASE / "ml_scraber" / (name+".jsonl")
        ref = {norm(r["text"]) for r in rows(p)}
        refs[name] = dict(sha256=digest(p), overlaps={k: len(v & ref) for k, v in texts.items()})
    return dict(cross=cross, references=refs, template_trigram_jaccard_ge_085=near_duplicates(bags))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory), sort_keys=True, indent=2))
