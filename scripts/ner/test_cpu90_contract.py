"""Mutation tests for the contest JSONL format-penalty table."""
import json
import math

import pytest

from cpu90_contract import INVALID_TYPE, categories, evaluate


GOLD = {
    "text": {
        "seen-a": {"length": 30, "spans": [["EMAIL", [3, 10]]]},
        "seen-b": {"length": 20, "spans": [["БИК", [5, 14]]]},
        "shift-a": {"length": 20, "spans": [["EMAIL", [1, 8]]]},
    },
    "image": {
        "seen-a": {"size": [100, 100], "boxes": [["EMAIL", [0, 0, 10, 10]]]},
        "shift-a": {"size": [100, 100], "boxes": [["EMAIL", [0, 0, 10, 10]]]},
    },
}


def _answers(mode):
    rows = []
    labels = categories()
    for identifier, doc in GOLD[mode].items():
        row = {"id": identifier, "entities": []}
        if mode == "image":
            row["page"] = 0
        for kind, region in doc["spans" if mode == "text" else "boxes"]:
            entity = {"type": kind, "category": labels[kind], "confidence": .9}
            if mode == "text":
                entity.update(start=region[0], end=region[1])
            else:
                entity["bbox"] = region.copy()
            row["entities"].append(entity)
        rows.append(row)
    return rows


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def output(tmp_path):
    _write(tmp_path / "text_pred.jsonl", _answers("text"))
    _write(tmp_path / "img_pred.jsonl", _answers("image"))
    return tmp_path


def _counts(report, kind, mode="text", group="seen"):
    row = report["datasets"][group][mode]["per_class"][kind]
    return (row["matched"], row["predicted"] - row["matched"],
            row["gold"] - row["matched"])


def test_perfect_and_confidence_not_scored(output):
    rows = _answers("text")
    rows[0]["entities"][0]["confidence"] = 0
    _write(output / "text_pred.jsonl", rows)
    report = evaluate(GOLD, output)
    assert all(group["local_mix"] == 1 for group in report["datasets"].values())


@pytest.mark.parametrize("filename, mode", [
    ("text_pred.jsonl", "text"), ("img_pred.jsonl", "image")])
@pytest.mark.parametrize("problem", ["missing", "non_utf8"])
def test_whole_file_penalty(output, filename, mode, problem):
    path = output / filename
    if problem == "missing":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes() + b"\xff")
    report = evaluate(GOLD, output)
    assert not report["format"]["file_valid"][mode]
    for group, result in report["datasets"].items():
        assert result[mode]["Q_active"] == 0
        assert _counts(report, "EMAIL", mode, group) == (0, 0, 1)


@pytest.mark.parametrize("problem", ["missing", "invalid_json", "missing_id",
                                      "missing_entities", "entities_wrong_type",
                                      "array", "blank", "unknown_id"])
def test_ignored_record_and_fn(output, problem):
    rows = _answers("text")
    changed = rows.pop(0)
    if problem == "missing_id":
        changed.pop("id")
    elif problem == "missing_entities":
        changed.pop("entities")
    elif problem == "entities_wrong_type":
        changed["entities"] = {}
    elif problem == "unknown_id":
        changed["id"] = "alien-2"
    elif problem == "array":
        changed = []
    if problem not in {"missing", "invalid_json", "blank"}:
        rows.insert(0, changed)
    path = output / "text_pred.jsonl"
    _write(path, rows)
    if problem in {"invalid_json", "blank"}:
        with path.open("a", encoding="utf-8") as file:
            file.write("{broken\n" if problem == "invalid_json" else "\n")
    report = evaluate(GOLD, output)
    assert _counts(report, "EMAIL") == (0, 0, 1)
    assert _counts(report, "БИК") == (1, 0, 0)
    assert report["datasets"]["shift"]["local_mix"] == 1


@pytest.mark.parametrize("page", [1, -1, "0", True, None, "missing"])
def test_unknown_or_missing_page_ignored(output, page):
    rows = _answers("image")
    rows[0]["page"] = page
    if page == "missing":
        rows[0].pop("page")
    _write(output / "img_pred.jsonl", rows)
    assert _counts(evaluate(GOLD, output), "EMAIL", "image") == (0, 0, 1)


@pytest.mark.parametrize("first_empty", [False, True])
def test_duplicate_record_first_wins(output, first_empty):
    rows = _answers("text")
    duplicate = {"id": rows[0]["id"], "entities": []}
    rows.insert(0 if first_empty else 1, duplicate)
    _write(output / "text_pred.jsonl", rows)
    report = evaluate(GOLD, output)
    assert _counts(report, "EMAIL") == ((0, 0, 1) if first_empty else (1, 0, 0))
    assert report["format"]["files"]["text"]["duplicate_record"] == 1


def test_duplicate_entity_is_fp(output):
    rows = _answers("text")
    rows[0]["entities"].append(rows[0]["entities"][0].copy())
    _write(output / "text_pred.jsonl", rows)
    assert _counts(evaluate(GOLD, output), "EMAIL") == (1, 1, 0)


@pytest.mark.parametrize("field,value", [
    ("category", None), ("category", "Общедоступные"),
    ("confidence", None), ("confidence", 1.1), ("confidence", -0.1),
    ("confidence", "0.8"), ("confidence", True),
    ("start", None), ("start", -1), ("start", 10), ("start", 3.0),
    ("end", None), ("end", 31), ("end", 2),
])
def test_text_entity_fp_and_fn(output, field, value):
    rows = _answers("text")
    if value is None:
        rows[0]["entities"][0].pop(field)
    else:
        rows[0]["entities"][0][field] = value
    _write(output / "text_pred.jsonl", rows)
    report = evaluate(GOLD, output)
    assert _counts(report, "EMAIL") == (0, 1, 1)
    assert _counts(report, "БИК") == (1, 0, 0)


@pytest.mark.parametrize("kind", ["NOT_OFFICIAL", "IP", None, [], ""])
def test_type_fp_wrong_class_and_macro_penalty(output, kind):
    rows = _answers("text")
    entity = rows[0]["entities"][0]
    if kind is None:
        entity.pop("type")
    else:
        entity["type"] = kind
    _write(output / "text_pred.jsonl", rows)
    report = evaluate(GOLD, output)
    assert _counts(report, "EMAIL") == (0, 0, 1)
    predicted_class = kind if isinstance(kind, str) and kind else INVALID_TYPE
    assert _counts(report, predicted_class) == (0, 1, 0)
    assert report["datasets"]["seen"]["text"]["Q_active"] == pytest.approx(1/3)


@pytest.mark.parametrize("box", [None, [], [0, 0, 0, 10], [10, 0, 0, 10],
                                     [0, 0, 10, 0], [101, 0, 110, 10],
                                     [0, 0, "10", 10], [True, 0, 10, 10]])
def test_invalid_box_penalty(output, box):
    rows = _answers("image")
    entity = rows[0]["entities"][0]
    if box is None:
        entity.pop("bbox")
    else:
        entity["bbox"] = box
    _write(output / "img_pred.jsonl", rows)
    assert _counts(evaluate(GOLD, output), "EMAIL", "image") == (0, 1, 1)


@pytest.mark.parametrize("box,expected", [([-3, -5, 10, 10], 1),
                                            ([-3.4, 0, 5, 10], .5)])
def test_clipped_and_fractional_bbox(output, box, expected):
    rows = _answers("image")
    rows[0]["entities"][0]["bbox"] = box
    _write(output / "img_pred.jsonl", rows)
    report = evaluate(GOLD, output)
    assert _counts(report, "EMAIL", "image") == (1, 0, 0)
    assert report["datasets"]["seen"]["image"]["Q_active"] == expected
    assert report["format"]["groups"]["seen"]["image"]["clipped_bbox"] == 1


def test_invalid_constant_is_not_json(output):
    path = output / "text_pred.jsonl"
    rows = _answers("text")
    rows[0]["entities"][0]["confidence"] = math.nan
    _write(path, rows)
    report = evaluate(GOLD, output)
    assert _counts(report, "EMAIL") == (0, 0, 1)
    assert report["format"]["files"]["text"]["invalid_json_line"] == 1


def test_json_valid_overflow_confidence_is_entity_fp(output):
    rows = _answers("text")
    _write(output / "text_pred.jsonl", rows)
    path = output / "text_pred.jsonl"
    path.write_text(path.read_text().replace("0.9", "1e309", 1), encoding="utf-8")
    assert _counts(evaluate(GOLD, output), "EMAIL") == (0, 1, 1)


def test_entity_non_object_penalized(output):
    rows = _answers("text")
    rows[0]["entities"].append(None)
    _write(output / "text_pred.jsonl", rows)
    report = evaluate(GOLD, output)
    assert _counts(report, "EMAIL") == (1, 0, 0)
    assert _counts(report, INVALID_TYPE) == (0, 1, 0)


def test_unknown_record_is_ignored_even_with_entities(output):
    rows = _answers("image")
    rows.append({**rows[0], "id": "missing-image"})
    _write(output / "img_pred.jsonl", rows)
    report = evaluate(GOLD, output)
    assert _counts(report, "EMAIL", "image") == (1, 0, 0)
    assert report["format"]["files"]["image"]["unknown_id_or_page"] == 1
