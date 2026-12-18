"""Synthetic tests for the standalone gold audit. No detector imports."""
import pytest
from PIL import ImageFont

import cpu90_gold_review as audit


def label(start, value, kind):
    return {"start": start, "end": start + len(value), "type": kind, "text": value}


def test_insertions_accumulate_across_repeated_values_and_unicode():
    text = "😀 X a@fake.a a@fake.a X"
    entities = [label(2, "X", "ИМЯ"), label(4, "a@a", "EMAIL"),
                label(8, "a@a", "EMAIL"), label(12, "X", "ИМЯ")]
    fixed, issues = audit.public_offsets(text, entities)
    assert [i["delta"] for i in issues] == [[0, 5], [5, 10], [10, 10]]
    assert entities[3]["start"] == 12
    assert fixed[3]["start"] == 22
    assert [text[e["start"]:e["end"]] for e in fixed] == ["X", "a@fake.a", "a@fake.a", "X"]
    assert all("text" not in issue for issue in issues)


@pytest.mark.parametrize("text,entity", [
    ("a@else.a", label(0, "a@a", "EMAIL")),
    ("a@fake.a", label(0, "a@a", "ЛОГИН")),
    ("X X", label(1, "X", "ИМЯ")),
])
def test_unexplained_mismatch_is_not_relocated(text, entity):
    with pytest.raises(ValueError):
        audit.public_offsets(text, [entity])


def test_repeated_text_conflicts_and_invalid_offsets():
    allowed = {"ИМЯ": "Иные", "ФАМИЛИЯ": "Иные"}
    data = [{"id": "1", "text": "QA", "entities": [label(0, "QA", "ИМЯ")]},
            {"id": "2", "text": "QA", "entities": [label(0, "QA", "ФАМИЛИЯ")]},
            {"id": "2", "text": "QB", "entities": [label(1, "B", "ИМЯ"),
                    label(0, "QB", "ИМЯ"), label(2, "C", "ИМЯ")]}]
    result = audit.audit_rows(data, allowed, allowed)
    assert result["structural_issues"] == {"duplicate_id": 1, "conflicting_exact_copy": 1,
                                             "bounds": 1, "overlap": 1}


def test_official_counts_and_nested_country_are_separate():
    data = [{"id": "x", "text": "РФ паспорт", "entities": [label(3, "паспорт", "X")]},
            {"id": "y", "text": "МВД РФ", "entities": [label(0, "МВД РФ", "Y")]}]
    result = audit.audit_rows(data, {"Y": "Иные"}, {"X": "Иные", "Y": "Иные"})
    assert result["official_entities"] == 1
    assert result["extension_only_rows"] == 1
    assert result["uncovered_country_candidates"]["mentions"] == 1


def test_multiline_rectangles_separate_foreign_text():
    font = ImageFont.truetype("DejaVuSansMono.ttf", 32)
    text = "B " + ("u" * 70) + " AA BCC"
    old, new, wrapped = audit.geometry(text, [[0, 1, "Y"], [73, len(text), "X"]], font)
    assert wrapped == ["X"]
    assert len(audit.overlaps([b for _, b in old])) == 1
    assert audit.overlaps([b for _, b in new["boxes"]]) == []
    assert len(new["boxes"]) == 3
    assert audit.overlaps([[1, 1, 5, 5], [1, 5, 5, 7]]) == []
