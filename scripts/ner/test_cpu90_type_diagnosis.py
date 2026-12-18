from collections import Counter
import json

import pytest

from cpu90_error_view import build, enriched
from cpu90_type_diagnosis import HERE, geometry, feature_group, rows, digest


def test_comparison_geometry():
    target = (2, 5, "a")
    assert geometry(target, (2, 5, "b")) == "same"
    assert geometry(target, (3, 5, "b")) == "inner"
    assert geometry(target, (1, 6, "b")) == "outer"
    assert geometry(target, (1, 3, "b")) == "partial"
    with pytest.raises(ValueError):
        geometry(target, (5, 6, "b"))
    assert feature_group("type:ИМЯ|right:0:слово") == "right"
    assert feature_group("type:ИМЯ|upper") == "shape"


@pytest.mark.parametrize("panel,final,proposal", [("dev", 233, 1377), ("reviewed", 2, 27)])
def test_substitutions_each_counted_once(panel, final, proposal):
    path = HERE/f"{panel}-types.jsonl"
    summary = json.loads((HERE/f"{panel}-type-summary.json").read_text())
    assert digest(path) == summary["prediction_hash"]
    cases = list(rows(path))
    assert len({(e["id"], *e["gold"]) for e in cases}) == final+proposal
    assert Counter(e["event"] for e in cases) == {"final": final, "proposal": proposal}
    for e in cases:
        p = e["predicted"]
        assert p["span"][2] != e["gold"][2]
        if e["event"] == "proposal":
            assert not e["ablation"] and not p["final_origin"]
        else:
            assert p["final_origin"] and p["span"] in e["ablation"]["removed"]
        if p["status"].startswith("passed_"):
            assert p["verifier"]["passed"] and p["verifier"]["score"] > p["verifier"]["threshold"]
    rendered = [i["detail"] for d in enriched(panel) for i in d["issues"] if "detail" in i]
    assert len(rendered) == len(cases)


def test_portable_report():
    assert build() == (HERE/"errors.html").read_text(encoding="utf-8")
