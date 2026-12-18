import json

import pytest

import cpu90_label_review as audit


def document():
    return {"id": "test1", "text": "😀\r\nIP 192.0.2.5",
            "entities": [{"type": "IP", "start": 6, "end": 15}]}


def test_offsets_and_independent_comparison():
    data = document()
    second = {"id": "test1", "text_sha256": audit.digest(data["text"]),
              "entities": [{"type": "IP", "start": 6, "end": 14}]}
    report = audit.review([data], [second])
    assert not report["review_counts"]
    assert report["second_pass"]["matched_entities"] == 0
    assert report["second_pass"]["differences"] == [
        {"id": "test1", "original_only": [(6, 15, "IP")], "second_only": [(6, 14, "IP")]}]
    assert "192.0.2.5" not in json.dumps(report)
    second["text_sha256"] = audit.digest(data["text"].replace("\r", ""))
    with pytest.raises(ValueError, match="changed"):
        audit.review([data], [second])


@pytest.mark.parametrize("change", [{"start": True}, {"start": 15}, {"start": -1},
                                    {"end": 16}, {"type": "unknown"}, {"category": "wrong"}])
def test_reject_invalid_spans(change):
    row = document()
    row["entities"][0].update(change)
    with pytest.raises(ValueError):
        audit.review([row])


def test_reject_overlaps_and_duplicates():
    row = document()
    with pytest.raises(ValueError, match="repeated"):
        audit.review([row, row])
    row["entities"] *= 2
    with pytest.raises(ValueError, match="Overlapping"):
        audit.review([row])


def test_context_repeats_and_missing_labels():
    a = document()
    b = dict(a, id="test2", text=a["text"].replace("IP", "ip"))
    c = dict(a, id="test3", entities=[])
    result = audit.review([a, b, c])
    assert result["total_entities"] == 2
    assert result["distinct_typed_values"] == result["positive_templates"] == 1
    assert result["distinct_positive_value_bags"] == 1
    assert result["review_counts"] == {"review_unlabelled_signal": 1}


def test_shortcuts_are_not_errors():
    row = {"id": "case", "text": "Курьер. Паспорт РФ", "entities": []}
    assert audit.review([row])["review_counts"] == {"context_country": 1, "context_role": 1}
