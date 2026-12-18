"""Local JSONL penalties and official IoU scoring for cpu90_e2e gold.json.

The e2e gold format represents text IDs and PNG document IDs (page zero).
Missing or non-string entity types have no identifiable class in the spec;
we account for them under a dedicated synthetic class receiving zero Q.
A malformed entities array is treated as an invalid record, like a missing
entities field. Diagnostics count issues separately from entity penalties.
"""
import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import v3_ocr as geometry


ROOT = Path(__file__).resolve().parents[2]
FILES = {"text": "text_pred.jsonl", "image": "img_pred.jsonl"}
GROUPS = ("seen", "shift")
INVALID_TYPE = "<missing-or-invalid-type>"


def categories():
    result = {}
    for line in (ROOT / "extracted/docs/classes.md").read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\|[^|]*\(`([^`]+)`\)", line)
        if match:
            result[match[1]] = line.rstrip("| ").rsplit("|", 1)[-1].strip()
    if len(result) != 51:
        raise ValueError("Expected the 51 official classes")
    return result


def _text_iou(a, b):
    if b is None:
        return 0.0
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0]))


def _finite(value):
    return type(value) in (int, float) and (type(value) is int or math.isfinite(value))


def _coordinates(mode, entity, source, diagnostics):
    if mode == "text":
        start, end = entity.get("start"), entity.get("end")
        if type(start) is int and type(end) is int and 0 <= start < end <= source["length"]:
            return [start, end]
    else:
        bbox = entity.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4 and all(map(_finite, bbox)):
            x, y, right, bottom = bbox
            if x < right and y < bottom:
                width, height = source["size"]
                clipped = [max(0, min(width, x)), max(0, min(height, y)),
                           max(0, min(width, right)), max(0, min(height, bottom))]
                if clipped != bbox:
                    diagnostics["clipped_bbox"] += 1
                if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                    return clipped
    diagnostics["invalid_coordinates"] += 1
    return None


def _entity(mode, entity, source, labels, diagnostics):
    if not isinstance(entity, dict):
        diagnostics["invalid_entity_object"] += 1
        return INVALID_TYPE, None

    kind = entity.get("type")
    if not isinstance(kind, str) or not kind:
        diagnostics["missing_or_invalid_type"] += 1
        kind = INVALID_TYPE
    if kind not in labels:
        if kind != INVALID_TYPE:
            diagnostics["unknown_type"] += 1
        return kind, None

    category_ok = entity.get("category") == labels[kind]
    confidence = entity.get("confidence")
    confidence_ok = _finite(confidence) and 0 <= confidence <= 1
    if not category_ok:
        diagnostics["invalid_category"] += 1
    if not confidence_ok:
        diagnostics["invalid_confidence"] += 1
    region = _coordinates(mode, entity, source, diagnostics)
    return kind, region if category_ok and confidence_ok else None


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _records(path, mode, expected, diagnostics):
    """Read valid structural records, using the first for each known input ID."""
    try:
        raw = path.read_bytes()
    except OSError:
        diagnostics["missing_or_unreadable_file"] += 1
        return None, None
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = raw.decode("utf-8")
    except UnicodeDecodeError:
        diagnostics["non_utf8_file"] += 1
        return None, digest

    records = {}
    lines = data.split("\n")
    if lines[-1] == "":
        lines.pop()
    for line in lines:
        try:
            row = json.loads(line, parse_constant=_invalid_constant)
        except (ValueError, RecursionError):
            diagnostics["invalid_json_line"] += 1
            continue
        required = ("id", "entities") if mode == "text" else ("id", "page", "entities")
        if (not isinstance(row, dict) or any(key not in row for key in required)
                or not isinstance(row["entities"], list)):
            diagnostics["invalid_record"] += 1
            continue
        identifier = row["id"]
        if (not isinstance(identifier, str) or identifier not in expected
                or (mode == "image" and (type(row["page"]) is not int or row["page"] != 0))):
            diagnostics["unknown_id_or_page"] += 1
            continue
        if identifier in records:
            diagnostics["duplicate_record"] += 1
            continue
        records[identifier] = row["entities"]
    return records, digest


class Scores:
    def __init__(self):
        self.totals = defaultdict(lambda: [0, 0, 0, 0.0])
        self.negative = self.false_alarms = 0

    def add(self, gold, predictions, similarity):
        geometry._score(self.totals, gold, predictions, similarity, 0.5)
        self.negative += not gold
        self.false_alarms += not gold and bool(predictions)

    def report(self, file_valid):
        summary = geometry._summary(self.totals)
        classes = summary["per_class"]
        if not file_valid:
            q = 0.0
        else:
            q = mean(row["q"] for row in classes.values()) if classes else None
        return {"Q_active": q, "classes": len(classes),
                "negative_pages": self.negative, "empty_fp": self.false_alarms,
                "micro": summary["micro"], "per_class": classes}


def evaluate(expected, output):
    labels = categories()
    scores = defaultdict(Scores)
    format_events = {mode: Counter() for mode in FILES}
    group_events = defaultdict(Counter)
    digests, counts, file_valid = {}, {}, {}
    for mode, name in FILES.items():
        records, digest = _records(output / name, mode, expected[mode], format_events[mode])
        file_valid[mode] = records is not None
        records = records or {}
        digests[name] = digest
        counts[mode] = len(expected[mode])
        for identifier, source in expected[mode].items():
            group = identifier.split("-")[0]
            if group not in GROUPS:
                raise ValueError(f"Unknown gold group: {group}")
            diagnostics = group_events[group, mode]
            if identifier not in records:
                diagnostics["missing_record"] += 1
            raw_predictions = records.get(identifier, ())
            predictions = [_entity(mode, item, source, labels, diagnostics)
                           for item in raw_predictions]
            if mode == "text":
                scores[group, mode].add(source["spans"], predictions, _text_iou)
            else:
                scores[group, mode].add(source["boxes"], predictions, geometry._iou)

    datasets = {}
    for group in GROUPS:
        text, image = (scores[group, mode].report(file_valid[mode]) for mode in FILES)
        text_q, image_q = text["Q_active"], image["Q_active"]
        datasets[group] = {
            "text": text, "image": image,
            "local_mix": .7 * text_q + .3 * image_q
            if text_q is not None and image_q is not None else None,
        }
    return {
        "datasets": datasets, "sha256": digests, "counts": counts,
        "format": {
            "file_valid": file_valid,
            "files": {mode: dict(events) for mode, events in format_events.items()},
            "groups": {
                group: {mode: dict(group_events[group, mode]) for mode in FILES}
                for group in GROUPS
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path, help="gold.json from cpu90_e2e.py")
    parser.add_argument("output", type=Path, help="directory with answer JSONL files")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    expected = json.loads(args.gold.read_text(encoding="utf-8"))
    report = evaluate(expected, args.output)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
