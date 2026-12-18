"""Assemble the local 70-label NER training split without fitting or evaluation."""

import hashlib
import json
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CYCLE = Path("experiments/ner/cycle/data")
HARD = Path("experiments/ner/hard-c4")
SCRABER = Path("experiments/ner/ml_scraber")
ROADMAP = SCRABER / "roadmap"
PILOT = ROADMAP / "pilot-v2"
OUT = SCRABER / "full/data"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    # Match the roadmap audit's text key, not its cross-source filtering policy.
    return "".join(unicodedata.normalize("NFKC", text).casefold().replace("\u0451", "\u0435").split())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_rows(path, expected=None, *, family_required=False):
    data = (ROOT / path).read_bytes()
    digest = sha256(data)
    if expected is not None:
        require(digest == expected["sha256"], f"Checksum mismatch: {path}")
    rows = {}
    for line_no, line in enumerate(data.split(b"\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        error = f"Invalid row or duplicate ID: {path}:{line_no}"
        require(isinstance(row, dict), error)
        uid, text, family = (row.get(k) for k in ("id", "text", "family_id"))
        require(isinstance(uid, str) and uid.strip() and uid not in rows
                and isinstance(text, str) and normalized(text), error)
        if family_required or "family_id" in row:
            require(isinstance(family, str) and family.strip(), error)
        rows[uid] = row
    require(rows and (expected is None or len(rows) == expected["rows"]), f"Bad row count: {path}")
    return rows, {"path": str(path), "sha256": digest, "rows": len(rows),
                  "rows_with_family_id": sum("family_id" in row for row in rows.values())}


def validated_spans(row, labels, where):
    text, entities = row["text"], row.get("entities")
    error = f"Invalid annotation: {where}:{row['id']}"
    require(isinstance(entities, list), error)
    spans = []
    for entity in entities:
        require(isinstance(entity, dict), error)
        start, end, kind = (entity.get(k) for k in ("start", "end", "type"))
        require(type(start) is int and type(end) is int and 0 <= start < end <= len(text)
                and isinstance(kind, str) and kind in labels and text[start:end].strip(), error)
        spans.append((start, end, kind))
    spans.sort()
    require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), error)
    return tuple(spans)


def annotations_agree(key, group):
    # Exact raw-text duplicates must agree on original offsets. For text variants,
    # only compare projections whose normalization is safe across both boundaries.
    by_text = {}
    for _, row, spans in group:
        text = row["text"]
        if by_text.setdefault(text, spans) != spans:
            return False
    if len(by_text) == 1:
        return True
    signatures = set()
    for text, spans in by_text.items():
        projected = []
        for start, end, kind in spans:
            pre, mid, post = map(normalized, (text[:start], text[start:end], text[end:]))
            if not mid or pre + mid + post != key:
                return False
            projected.append((len(pre), len(pre) + len(mid), kind))
        signatures.add(tuple(projected))
    return len(signatures) == 1


def main():
    metadata = {}

    def load_metadata(path, *, ledger=False):
        data = (ROOT / path).read_bytes()
        metadata[str(path)] = sha256(data)
        # The pilot verification ledger contains one JSON object on one line.
        return json.loads(data.strip() if ledger else data)

    cycle_manifest = load_metadata(CYCLE / "manifest.json")
    hard_manifest = load_metadata(HARD / "manifest.json")
    verification = load_metadata(PILOT / "verification.jsonl", ledger=True)
    roadmap_manifest = load_metadata(ROADMAP / "manifest.json")
    scraber_manifest = load_metadata(SCRABER / "data/manifest.json")
    label_path = CYCLE / "labels.json"
    label_bytes = (ROOT / label_path).read_bytes()
    label_map = json.loads(label_bytes)
    require(isinstance(label_map, dict) and set(label_map) == {str(i) for i in range(1, 71)}
            and all(isinstance(v, str) and v.strip() for v in label_map.values()), "Invalid label map")
    labels = set(label_map.values())
    require(len(labels) == 70 and labels == set(cycle_manifest["allowed_labels"]), "Invalid label taxonomy")

    sources = {}
    source_info = {}

    def source(name, path, expected, family_required=False):
        sources[name], source_info[name] = load_rows(path, expected, family_required=family_required)

    source("cycle", CYCLE / "train.jsonl", cycle_manifest["splits"]["train"])
    source("hard_c4", HARD / "pairs.jsonl",
           {"rows": hard_manifest["documents"], "sha256": hard_manifest["sha256"]}, True)
    for arm in ("general", "targeted"):
        accepted = verification[arm]
        source(arm, PILOT / f"{arm}.jsonl",
               {"rows": accepted["accepted"], "sha256": accepted["accepted_sha"]}, True)

    # Explicit, existing synthetic controls only; no discovery of other splits.
    controls = {}
    held, controls["hard_c4_held"] = load_rows(HARD / "experiment/held.jsonl", family_required=True)
    held_families = {r["family_id"] for r in held.values()}
    require(len(held) == 2000 and len(held_families) == 40
            and held == {uid: r for uid, r in sources["hard_c4"].items() if r["family_id"] in held_families},
            "Hard-C4 held rows must be the full 40-family experiment subset")
    controls["hard_c4_held"]["families"] = sorted(held_families)
    require(roadmap_manifest["synthetic_only"] is True, "Roadmap E0 controls must be synthetic")
    control_specs = [(f"roadmap_{split}", ROADMAP / f"controls/{split}.jsonl",
                      roadmap_manifest["splits"][split]) for split in ("calibration", "dev", "final")]
    control_specs += [(f"scraber_{split}", SCRABER / f"data/{split}.jsonl",
                       scraber_manifest["splits"][split]) for split in ("calibration", "dev")]
    control_texts, control_families = defaultdict(set), defaultdict(set)

    def index_control(name, rows):
        for row in rows.values():
            control_texts[normalized(row["text"])].add(name)
            if "family_id" in row:
                control_families[row["family_id"]].add(name)

    index_control("hard_c4_held", held)
    for name, path, expected in control_specs:
        rows, controls[name] = load_rows(path, expected)
        index_control(name, rows)

    statuses = ("hard_held_family", "synthetic_control_overlap", "conflict_quarantined",
                "duplicate", "retained")
    counts = {name: dict.fromkeys(statuses, 0) for name in sources}
    hits = {name: {control: {"exact_text": 0, "family_id": 0} for control in controls} for name in sources}
    groups = defaultdict(list)
    for name, rows in sources.items():
        for row in rows.values():
            spans = validated_spans(row, labels, source_info[name]["path"])
            key = normalized(row["text"])
            family = row.get("family_id")
            text_hits, family_hits = control_texts.get(key, ()), control_families.get(family, ())
            for control in text_hits:
                hits[name][control]["exact_text"] += 1
            for control in family_hits:
                hits[name][control]["family_id"] += 1
            if name == "hard_c4" and family in held_families:
                counts[name]["hard_held_family"] += 1
            elif text_hits or family_hits:
                counts[name]["synthetic_control_overlap"] += 1
            else:
                groups[key].append((name, row, spans))

    retained, quarantine = [], []
    retained_ids = set()
    for key, group in groups.items():
        if len(group) > 1 and not annotations_agree(key, group):
            quarantine.append({"normalized_text_sha256": sha256(key.encode("utf-8")),
                               "rows": [{"source": name, "id": row["id"]} for name, row, _ in group]})
            for name, _, _ in group:
                counts[name]["conflict_quarantined"] += 1
            continue
        name, row, spans = group[0]
        require(row["id"] not in retained_ids, f"Duplicate output ID: {row['id']}")
        retained_ids.add(row["id"])
        retained.append((row, spans))
        counts[name]["retained"] += 1
        for name, _, _ in group[1:]:
            counts[name]["duplicate"] += 1

    for name in sources:
        require(sum(counts[name].values()) == source_info[name]["rows"], f"Unaccounted rows: {name}")
        source_info[name]["counts"] = counts[name]
        source_info[name]["control_hits"] = hits[name]
    histogram = Counter(kind for _, spans in retained for _, _, kind in spans)
    train_bytes = b"".join((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                           for row, _ in retained)
    train = {"path": str(OUT / "train.jsonl"), "sha256": sha256(train_bytes), "rows": len(retained),
             "rows_without_entities": sum(not spans for _, spans in retained),
             "spans": sum(histogram.values()), "labels_observed": len(histogram),
             "spans_by_label": {kind: histogram[kind] for kind in sorted(labels)}}
    manifest = {
        "schema_version": 1,
        "scope": "Offline train assembly only; no cloud, closed tests, evaluation, or fitting.",
        "policy": {
            "text_key": "Exact equality after NFKC, casefold, Cyrillic yo-to-ye and whitespace removal.",
            "family_key": "Exact explicit family_id only; no inferred families or template IDs.",
            "duplicate_order": list(sources),
            "conflicts": "After control exclusions, quarantine every row in conflicting groups; "
                         "compare original offsets for identical text and safe normalized projections for variants.",
            "offsets": "Zero-based Unicode code points, end exclusive; original text/offsets preserved.",
            "control_hits": "Per-control hits are nonexclusive and include Hard-C4 held rows.",
            "limitations": "No fuzzy, template or value-level leakage check; pilot acceptance is not gold adjudication.",
            "unicode_version": unicodedata.unidata_version,
        },
        "generator": {"path": str(Path(__file__).resolve().relative_to(ROOT)),
                      "sha256": sha256(Path(__file__).read_bytes())},
        "source_metadata_sha256": metadata,
        "sources": source_info,
        "synthetic_controls": controls,
        "splits": {"train": train},
        "labels": {"path": str(OUT / "labels.json"), "source": str(label_path),
                   "sha256": sha256(label_bytes), "count": len(labels)},
        "quarantine": {"groups": len(quarantine), "rows": sum(len(g["rows"]) for g in quarantine),
                       "entries": quarantine},
    }
    out = ROOT / OUT
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as directory:
        staged = Path(directory)
        files = {"train.jsonl": train_bytes, "labels.json": label_bytes,
                 "manifest.json": (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
                 .encode("utf-8")}
        for name, data in files.items():
            (staged / name).write_bytes(data)
        for name in files:  # Publish the manifest last as the binding for both data files.
            (staged / name).replace(out / name)
    print(f"{OUT}: {train['rows']} rows, {train['spans']} spans, {len(labels)} labels; "
          f"{manifest['quarantine']['rows']} rows quarantined; train sha256={train['sha256']}")


if __name__ == "__main__":
    main()
