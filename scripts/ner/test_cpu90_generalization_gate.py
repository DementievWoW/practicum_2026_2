"""Integrity checks for the paired probes and their open regression screen."""
from collections import Counter
from copy import deepcopy

import pytest

import cpu90_generalization_gate as gate
from cpu90_diversity import fingerprint
from cpu90_external_overlap import digest, rows
from cpu90_reassign import assigned
from cpu90_rephrase import variants
from cpu90_sol_audit import load


def test_paired_perturbations():
    known, rewrite = variants()
    batches = dict(assigned(known, rewrite))
    assert len(known) == len(rewrite) == 440
    assert sum(not row["entities"] for row in known) == 120
    assert len({r["family"] for r in known}) == 80
    assert sum(len(row["entities"]) for row in known) == 1068
    for name, batch in {"rewrite": rewrite, **batches}.items():
        assert batch == list(rows(gate.DATA / f"{name}.jsonl"))
        assert [r["id"] for r in batch] == [r["id"] for r in known]
        assert [r for r in batch if not r["entities"]] == [r for r in known if not r["entities"]]
        for old, new in zip(known, batch, strict=True):
            if old["entities"]:
                assert old["text"] != new["text"]
                if name == "rewrite":
                    assert Counter(fingerprint(new)[2]) == Counter(fingerprint(old)[2])
                else:
                    assert not set(fingerprint(new)[2]) & set(fingerprint(old)[2])


@pytest.fixture
def baseline():
    refs = load(gate.DATA / "results.json")["results"]
    return {key: refs[key]["arms"]["release"] for key in gate.PANELS}


def increase(candidate, name):
    candidate[name]["text"]["Q_active"] += .001
    candidate[name]["score"] += .0007


def test_unchanged_and_familiar_only_are_not_gains(baseline):
    assert not gate.compare(baseline, baseline)["regressions"]
    assert not gate.compare(baseline, baseline)["passes_local_screen"]
    new = deepcopy(baseline)
    increase(new, "unseen")
    assert not gate.compare(baseline, new)["passes_local_screen"]
    increase(new, "reviewed")
    assert gate.compare(baseline, new)["passes_local_screen"]


@pytest.mark.parametrize("axis", ["text", "image"])
def test_negative_alarm_blocks_gain(baseline, axis):
    new = deepcopy(baseline)
    increase(new, "rewrite")
    new["reviewed"][axis]["empty_fp"] += 1
    result = gate.compare(baseline, new)
    assert not result["passes_local_screen"]
    assert result["regressions"] == [f"reviewed.{axis}.empty_fp"]


def test_reject_inconsistent_inputs_and_scores(baseline):
    new = deepcopy(baseline)
    new["unseen"]["text"]["micro"]["gold"] -= 1
    with pytest.raises(ValueError, match="control"):
        gate.compare(baseline, new)
    new = deepcopy(baseline)
    new["reviewed"]["score"] = float("nan")
    with pytest.raises(ValueError, match="invalid score"):
        gate.compare(baseline, new)


def test_open_screen_matches_records():
    report = gate.screen()
    assert report == load(gate.DATA / "gate.json")
    assert not report["independent_validation"]
    assert len(report["candidates"]) == 19
    assert not report["candidates"]["micro_union"]["passes_local_screen"]
    assert "rewrite.score" in report["candidates"]["micro_agree"]["regressions"]


def test_effect_records_are_linked():
    base = gate.DATA
    for name in ("components", "hints"):
        assert load(base / f"{name}.json")["results_sha256"] == digest(base / "results.json")
    times = load(base / "qwen-timing.json")
    assert times["sha256"] == digest(base / "rewrite.jsonl")
    assert times["reference_calls"] == times["counters"]["llm_calls"]
