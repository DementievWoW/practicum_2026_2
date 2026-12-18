"""Freeze train/dev/holdout from the pinned dual-v3 strict corpus, offline."""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from corpus import FRAMES
from corpus_c1 import ADDED_FRAMES
from corpus_hard import CONTEXTS, FOIL
from dual_label import extended_schema
from synthetic56 import SCENES

ROOT = Path(__file__).resolve().parents[2]
INPUT = Path("experiments/ner/dual-v3/strict.jsonl")
OUTPUT = ROOT / "experiments/ner/cycle/data"
INPUT_SHA256 = "c5f5eee7faa39e35fc84b56c035b43392cacd896ff23aaac6960d8d167b5dc18"
SEED = 42
RATIOS = {"train": 0.8, "dev": 0.1, "holdout": 0.1}
NAME_TYPES = ("ИМЯ", "ФАМИЛИЯ")
TRAIN_ID = re.compile(r"\[train[-_]\d+\]|\btrain[-_]\d+\b")
NUMBER = re.compile(r"\d+(?:[.,:/-]\d+)*")
TOKENS = re.compile(r"[^\W\d_]+|[\x00\x01]")
SLOT = "\x00"


def fold(value):
    return unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")


def layout(value):
    value = TRAIN_ID.sub("", fold(value))
    return " ".join(TOKENS.findall(NUMBER.sub("\x01", value)))


def masks(text, spans):
    # Keep a span-only key as well: literal replacement can erase ordinary words.
    literals = {fold(text[a:b]) for a, b, _ in spans if len(text[a:b]) > 1}
    repeat = re.compile(
        r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(literals, key=lambda x: (-len(x), x))))
        + r")(?!\w)"
    ) if literals else None
    parts = []
    previous = 0
    for a, b, _ in spans:
        parts.append(text[previous:a])
        previous = b
    parts.append(text[previous:])
    keys = [("layout", layout(SLOT.join(parts)))]
    if repeat:
        keys.append(("layout", layout(SLOT.join(repeat.sub(SLOT, fold(p)) for p in parts))))
    return keys


def compile_scenes(templates):
    parts = [re.split(r"\{\w*\}", template) for template in templates]
    next_scene = "|".join(re.escape(p[0]) for p in parts)
    boundary = r"(?=\s*$|\s+(?:" + next_scene + "))"
    return [re.compile(r"[^\r\n]+?".join(map(re.escape, p)) + boundary) for p in parts]


SYN_SCENES = {lang: compile_scenes(t[i] for t in SCENES) for i, lang in enumerate(("ru", "en"))}
C1_SCENES = {lang: compile_scenes(templates) for lang, templates in CONTEXTS.items()}
C1_HEADERS = {
    lang: [(prefix.split("{id}")[0], i) for i, (prefix, _, _) in enumerate(FRAMES[lang][:2] + added)]
    for lang, added in ADDED_FRAMES.items()
}


def scene_ids(text, patterns):
    result = []
    end = 0
    while end < len(text):
        for i, pattern in enumerate(patterns):
            match = pattern.match(text, end)
            if match:
                result.append(i)
                end = match.end()
                while end < len(text) and text[end].isspace():
                    end += 1
                break
        else:
            return None
    return tuple(sorted(result)) if result else None


def family(row):
    text, lang, provenance = row.text, row.language, row.origin
    if provenance == "syn56":
        _, _, body = text.partition(":")
        scenes = scene_ids(body.strip(), SYN_SCENES[lang])
        if scenes:
            return "syn56-scenes", scenes
    if provenance == "c1":
        for foil in FOIL[lang]:
            if text.startswith(foil):
                text = text[len(foil):]
                break
        for prefix, i in C1_HEADERS[lang]:
            if re.match(re.escape(prefix) + r"train[-_]\d+\b", text):
                return "c1-form", i
        body = re.sub(r"^\[train[-_]\d+\]\s*", "", text).strip()
        scenes = scene_ids(body, C1_SCENES[lang])
        if scenes:
            return "c1-scenes", scenes
    return None


RUSSIAN_FIRST_NAMES = {
    form: forms.split()[0]
    for forms in (
        "лев льва льву львом льве", "илья ильи илье илью ильей", "павел павла павлу павлом павле",
        "петр петра петру петром петре", "софия софии софию софией", "дарья дарьи дарье дарью дарьей",
        "майя майи майе майю майей", "мария марии марию марией", "наталья натальи наталье наталью натальей",
        "алиса алисы алисе алису алисой", "вера веры вере веру верой", "нина нины нине нину ниной",
    )
    for form in forms.split()
}


def name_key(label, value):
    value = fold(value)
    # Undo obvious Latin-in-Cyrillic OCR lookalikes, but not transliteration.
    if re.search(r"[а-я]", value):
        value = value.translate(str.maketrans("aeopcx", "аеорсх"))
    if not re.fullmatch(r"[^\W\d_]+(?:[ '\u2019-][^\W\d_]+)*", value):
        return None
    value = value.replace("\u2019", "'")
    if label == "ФАМИЛИЯ":
        value = re.sub(r"(ов|ев|ин)(?:ами|ыми|ой|ою|ая|ого|ому|ым|ом|ых|е|а|у|ы)$", r"\1", value)
        value = re.sub(r"(ск)(?:ий|ая|ого|ому|ой|ую|им|их|ими|ом)$", r"\1ий", value)
    elif re.search(r"[а-я]", value):
        value = RUSSIAN_FIRST_NAMES.get(value, value)
        value = re.sub(r"(антон|виктор|марк|тимур|егор|артем|иван|олег|максим|роман)(?:ом|а|у|е)$", r"\1", value)
    return value


@dataclass
class Row:
    record: dict
    source: str
    language: str
    text: str
    origin: str
    spans: list
    names: frozenset
    keys: list


def load_rows(allowed):
    rows = []
    seen = set()
    digest = hashlib.sha256()
    with (ROOT / INPUT).open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            r = json.loads(raw)
            uid, text, lang, source = (r[key] for key in ("id", "text", "language", "source"))
            if not all(isinstance(s, str) and s for s in (uid, text, lang, source)) or uid in seen:
                raise ValueError(f"Invalid or duplicate row: {uid!r}")
            seen.add(uid)
            spans, names = [], set()
            end = 0
            for e in sorted(r["entities"], key=lambda e: (e["start"], e["end"])):
                a, b, label = e["start"], e["end"], e["type"]
                if (type(a) is not int or type(b) is not int or not end <= a < b <= len(text)
                        or not text[a:b].strip() or label not in allowed):
                    raise ValueError(f"Invalid span or out-of-schema label: {uid}: {e}")
                spans.append((a, b, label))
                end = b
                if label in NAME_TYPES and (key := name_key(label, text[a:b])):
                    names.add((label, key))
            keys = [("raw", layout(text)), *masks(text, spans)]
            row = Row(r, source, lang, text, uid.partition(":")[0], spans, frozenset(names), keys)
            if key := family(row):
                keys.append(("family", key))
            rows.append(row)
    if len(rows) != 81_959 or digest.hexdigest() != INPUT_SHA256:
        raise ValueError("Pinned strict input changed")
    return rows


def group_rows(rows):
    # Connected components enforce every key, including cross-source collisions.
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        for key in row.keys:
            a, b = root(i), root(first.setdefault(key, i))
            parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    return groups


def allocate(groups):
    rng = random.Random(SEED)
    order = list(groups)
    rng.shuffle(order)
    rank = {g: i for i, g in enumerate(order)}
    strata = {g: Counter((r.source, r.language) for r in group) for g, group in groups.items()}
    total = sum(strata.values(), Counter())
    targets = {s: {k: n * p for k, n in total.items()} for s, p in RATIOS.items()}
    labels = {g: {label for r in group for _, _, label in r.spans} for g, group in groups.items()}
    label_groups = defaultdict(set)
    names = defaultdict(set)
    name_rows = Counter()
    for g, group in groups.items():
        for label in labels[g]:
            label_groups[label].add(g)
        for row in group:
            # A lexical key can never be reserved in one role while seen in another.
            for key in {key for _, key in row.names}:
                names[key].add(g)
            name_rows.update(row.names)

    assigned = {}
    counts = {s: Counter() for s in RATIOS}
    coverage = {s: set() for s in RATIOS}

    def put(g, split):
        assigned[g] = split
        counts[split].update(strata[g])
        coverage[split].update(labels[g])

    for label in sorted(label_groups, key=lambda label: (len(label_groups[label]), label)):
        if label not in coverage["train"]:
            g = min(label_groups[label], key=lambda g: (len(groups[g]), rank[g]))
            put(g, "train")

    reserved = defaultdict(set)
    for label, budget in zip(NAME_TYPES, (4, 16)):
        for script in ("cyrillic", "latin"):
            candidates = (
                (key, n) for (kind, key), n in name_rows.items()
                if kind == label and n >= 3
                and ("cyrillic" if re.search(r"[а-я]", key) else "latin") == script
            )
            ordered = sorted(candidates, key=lambda item: (-item[1], rank[min(names[item[0]], key=rank.get)], item[0]))
            selected = 0
            for key, _ in ordered:
                if any(assigned.get(g) == "train" for g in names[key]):
                    continue
                remaining = names[key] - assigned.keys()
                cost = sum((strata[g] for g in remaining), Counter())
                if any(counts["holdout"][k] + n > targets["holdout"][k] * 0.45 for k, n in cost.items()):
                    continue
                for g in sorted(remaining):
                    put(g, "holdout")
                reserved[label].add(key)
                selected += 1
                if selected == budget:
                    break

    # Give evaluation rare-label examples where they fit, without moving train
    # coverage or the reserved names. Labels in a single group must stay in train.
    by_rarity = sorted(label_groups, key=lambda label: (len(label_groups[label]), label))
    for label in by_rarity:
        for split in ("dev", "holdout"):
            if label in coverage[split]:
                continue
            candidates = (
                g for g in label_groups[label] if g not in assigned
                and all(counts[split][k] + n <= targets[split][k] * 0.9 for k, n in strata[g].items())
            )
            g = min(candidates, key=lambda g: (len(groups[g]), rank[g]), default=None)
            if g is not None:
                put(g, split)

    def loss_change(g, split):
        return sum(
            n * (2 * (counts[split][k] - targets[split][k]) + n) / total[k] ** 2
            for k, n in strata[g].items()
        )

    for g in sorted(order, key=lambda g: -len(groups[g])):
        if g not in assigned:
            put(g, min(RATIOS, key=lambda s: loss_change(g, s)))
    if set(label_groups) != coverage["train"]:
        raise RuntimeError("Train lost labels")
    return assigned, reserved, {label: len(gs) for label, gs in label_groups.items()}


def publish(groups, assigned, reserved, label_groups, allowed):
    rows = {s: [] for s in RATIOS}
    group_ids = {s: set() for s in RATIOS}
    for g, split in assigned.items():
        rows[split].extend(groups[g])
        group_ids[split].add(g)
    labels = {s: Counter(label for r in part for _, _, label in r.spans) for s, part in rows.items()}
    keys = {s: {key for r in part for key in r.keys} for s, part in rows.items()}
    sources = {s: {r.source for r in part} for s, part in rows.items()}
    names = {s: {key for r in part for _, key in r.names} for s, part in rows.items()}
    by_role = {s: {label: {key for r in part for kind, key in r.names if kind == label}
                   for label in NAME_TYPES} for s, part in rows.items()}
    overlap = {}
    for a, b in combinations(RATIOS, 2):
        common = keys[a] & keys[b]
        if common:
            raise RuntimeError(f"Template leakage: {a} / {b}")
        overlap[f"{a}:{b}"] = {
            "sources": sorted(sources[a] & sources[b]),
            "template_keys": len(common),
            "lemma_keys_any_name_role": len(names[a] & names[b]),
            "lemma_keys_by_role": {k: len(by_role[a][k] & by_role[b][k]) for k in NAME_TYPES},
            "unseen_lemmas_in_right_vs_left_by_role": {k: len(by_role[b][k] - names[a]) for k in NAME_TYPES},
        }

    reserved_stats = {}
    seen = names["train"] | names["dev"]
    for label in NAME_TYPES:
        held = reserved[label]
        if held & seen or held - by_role["holdout"][label]:
            raise RuntimeError(f"Reserved name leakage: {label}")
        reserved_stats[label] = {
            "reserved_keys": len(held),
            "rows_with_reserved_key": sum(any((label, key) in r.names for key in held) for r in rows["holdout"]),
            "all_holdout_keys_unseen_in_train_and_dev": len(by_role["holdout"][label] - seen),
        }

    source_labels = defaultdict(set)
    for part in rows.values():
        for r in part:
            source_labels[r.source].update(label for _, _, label in r.spans)
    exclusive = {s: sorted(ks - set().union(*(v for k, v in source_labels.items() if k != s)))
                 for s, ks in source_labels.items()}

    manifest = {
        "version": 1,
        "seed": SEED,
        "target_fractions": RATIOS,
        "input": {"path": str(INPUT), "rows": sum(map(len, rows.values())), "sha256": INPUT_SHA256},
        "allowed_labels": sorted(allowed),
        "input_missing_labels": sorted(allowed - set().union(*labels.values())),
        "groups_per_label": label_groups,
        "splits": {},
        "pairwise_overlap": overlap,
        "holdout_name_reservation": reserved_stats,
        "unseen_source_holdout": {"created": False, "source_exclusive_labels": exclusive},
        "method": {
            "templates": "Transitive groups over normalized raw and untyped masked layouts across sources/languages; mask spans and same-row literal repeats, strip train IDs, and normalize number runs, case, and separators. Join C1 form families and unordered C1/syn56 scene combinations, including bilingual equivalents where recognized.",
            "assignment": "Reserve train label coverage first; reserve feasible name keys by role and script for holdout, then give eval splits rare labels where groups fit. Assign remaining groups largest first by change in squared source-language stratum error with seeded tie order.",
            "limitations": "Template detection is heuristic outside known forms/scene combinations; individual clauses and unannotated or altered values can recur. Name keys are conservative normalization/light Russian suffix rules, not a morphology lexicon or transliteration; only tagged first names and surnames are checked, and non-reserved names can recur. Source-exclusive labels prevent a source-disjoint holdout without sacrificing train coverage.",
            "use": "Use dev for tuning; use holdout only for final evaluation. No model or evaluation scores informed this split.",
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for split, part in rows.items():
        if not part:
            raise RuntimeError(f"Empty split: {split}")
        path = OUTPUT / f"{split}.jsonl"
        tmp = path.with_suffix(".jsonl.tmp")
        digest = hashlib.sha256()
        counts = defaultdict(Counter)
        origins = defaultdict(Counter)
        with tmp.open("wb") as stream:
            for r in sorted(part, key=lambda r: r.record["id"]):
                line = (json.dumps(r.record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                stream.write(line)
                digest.update(line)
                counts[r.source][r.language] += 1
                origins[r.origin][r.language] += 1
        tmp.replace(path)
        manifest["splits"][split] = {
            "rows": len(part), "sha256": digest.hexdigest(), "groups": len(group_ids[split]),
            "sources_by_language": counts, "id_origins_by_language": origins,
            "label_counts": labels[split], "label_types": len(labels[split]),
            "missing_labels": sorted(allowed - labels[split].keys()),
            "template_keys_by_kind": Counter(kind for kind, _ in keys[split]),
            "recognized_family_rows_by_kind": Counter(
                key[0] for r in part for kind, key in r.keys if kind == "family"
            ),
            "lemma_keys_by_role": {k: len(v) for k, v in by_role[split].items()},
        }
        print(f"{split}: {len(part)} rows, {len(labels[split])} labels, {digest.hexdigest()}")
    body = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    tmp = OUTPUT / "manifest.json.tmp"
    tmp.write_bytes(body)
    tmp.replace(OUTPUT / "manifest.json")
    print(f"manifest: {hashlib.sha256(body).hexdigest()}")


def main():
    allowed = set(extended_schema())
    if len(allowed) != 70:
        raise ValueError("Expected the canonical 70-label schema")
    groups = group_rows(load_rows(allowed))
    assigned, reserved, label_groups = allocate(groups)
    publish(groups, assigned, reserved, label_groups, allowed)


if __name__ == "__main__":
    main()
