from collections import Counter
import json

import pytest

from cpu90_error_clusters import HERE, diagnose, matching, optimistic, origin, rows
from cpu90_ocr_errors23 import audit


def test_conflict_and_removal():
    g = (0, 5, "A")
    p = (0, 4, "B")
    src = {"lex": [g], "eligible_lex": [g]}
    assert diagnose(g, [p], src, {"pre": [g], "post": [p]})[:2] == ("stage_removed", "post")
    assert diagnose(g, [p], src, {})[0] == "candidate_with_conflict"
    assert diagnose(g, [], src, {})[0] == "ml_not_selected"
    assert diagnose(g, [], {"x": [(0, 2, "A")]}, {})[0] == "poor_boundaries"
    assert diagnose(g, [], {"x": [p]}, {})[0] == "other_type_only"
    assert diagnose(g, [], {}, {})[0] == "no_overlap"
    assert origin(g, {"x": [g], "y": [], "z": [g]}) == "z"


def test_unique_matching_and_upper():
    a, b = (0, 2, "A"), (2, 4, "A")
    assert matching([a], [(0, 4, "A")]) == {a: (0, 4, "A")}
    with pytest.raises(ValueError):
        matching([a, b], [(0, 4, "A")])
    assert optimistic([1, 0, 0]) == .5


def test_full_ledger_reconciles():
    for name in ("dev", "reviewed"):
        report = json.loads((HERE/f"{name}-errors.json").read_text())
        cases = list(rows(HERE/f"{name}-issues.jsonl"))
        assert len({c["id"] for c in cases}) == len(cases) == report["affected"]
        counts = Counter(e["kind"] for row in cases for e in row["issues"])
        assert counts == report["summary"]["counts"]
        assert sum(report["summary"]["fn_reasons"].values()) == counts["FN"]
        assert sum(report["summary"]["fp_reasons"].values()) == counts["FP"]
        assert report["q"] <= report["upper_fixed_classes"]["filter_only"] <= report["upper_fixed_classes"]["perfect_selection"]
        if name == "dev":
            grouped = Counter(row["cluster"] for row in cases)
            assert grouped == {k: v["documents"] for k, v in report["lexical"]["clusters"].items()}


def test_paired_ocr_report():
    result = audit(HERE/"replay/reviewed/paired.jsonl")
    assert result == json.loads((HERE/"ocr-reviewed.json").read_text())
