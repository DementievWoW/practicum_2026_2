"""Evaluation code is offline research tooling. It is not shipped with predict.py."""
import json
from itertools import chain

import numpy as np
import pytest

import cpu90_blind_check as blind
import cpu90_external_run as runner
import cpu90_external_score as score
import cpu90_token_spacing as spacing


def ent(k, a=0, b=1):
    return {"start": a, "end": b, "type": k}


def test_projection_is_corpus_wide_and_predictions_on_empty_rows_count():
    e = ent("ГОРОД")
    rows = [({"text": "a", "entities": [e]}, [[e], [e]]),
            ({"text": "b", "entities": [ent("PERSON")]}, [[ent("ФАМИЛИЯ")], [e]])]
    result = score.evaluate("pow", rows, False)
    assert result["classes"] == ["ГОРОД"]
    assert result["baseline"]["macro_q"] == 1
    assert result["candidate"]["macro_q"] == pytest.approx(2/3)
    assert result["candidate"]["predictions_on_documents_without_mapped_gold"] == 1
    assert result["baseline"]["excluded_predictions"] == 1
    assert result["changed_document_exact_errors"] == {"worse": 1}


def test_partial_iou_is_distinct_from_exact_f1():
    gold = ent("EMAIL", 0, 4)
    row = {"text": "abcd", "entities": [gold]}
    result = score.evaluate("pow", [(row, [[ent("EMAIL", 0, 2)], [gold]])], False)
    assert result["baseline"]["macro_q"] == .5
    assert result["baseline"]["exact_tp"] == 0
    assert result["candidate"]["exact_micro_f1"] == 1


def test_template_masks_names_numbers_and_whitespace():
    assert score.template("Ａ 123 xyz", [("ИМЯ", (6, 9))]) == score.template(
        "a   42   abc", [("ИМЯ", (9, 12))])
    assert score.template("abcd", [("outer", (0, 4)), ("name", (0, 2))]) == "<outer>"


def test_coarse_merging_order_separator_and_repeated_type():
    items = [ent("ФАМИЛИЯ", 2, 3), ent("ИМЯ"), ent("ИМЯ", 4, 5)]
    assert score.predicted("X Y Z", items, {"PERSON"}, True) == [
        ("PERSON", (0, 3)), ("PERSON", (4, 5))]
    assert score.predicted("X,Y Z", items, {"PERSON"}, True) == [
        ("PERSON", (0, 1)), ("PERSON", (2, 5))]
    assert score.predicted("X Y Z", items, {"PERSON"}, False) == []


def test_coarse_rejects_mixed_levels():
    row = {"text": "a", "entities": [ent("ИМЯ")]}
    with pytest.raises(ValueError, match="already grouped"):
        score.evaluate("pow", [(row, [[], []])], True)


def test_inn_does_not_merge_neighbours():
    entities = [ent("ИНН_ФЛ"), ent("ИНН_ЮЛ", 2, 3)]
    assert score.predicted("x y", entities, {"INN"}, True) == [("INN", (0, 1)), ("INN", (2, 3))]


def test_constant_bootstrap_support():
    # A missing class has zero numerator in both arms. One extra FP must not
    # shrink the weight of the correctly predicted first class in only one arm.
    block = np.array([[[2., 2.], [0., 0.]], [[2., 2.], [0., 1.]]])
    assert score.interval({"one": block}, 5)["delta_95"] == [0, 0]


def test_negative_audit_distinguishes_projection():
    rows = [({"id": "a", "text": "a", "entities": []}, [[], [ent("ИМЯ")]]),
            ({"id": "b", "text": "b", "entities": [ent("ИМЯ")]}, [[], [ent("ИМЯ")]])]
    counts = score.negative_audit(rows, {"EMAIL"})
    assert counts["source_unlabelled_documents"] == 1
    assert counts["all"]["added"] == 1 and counts["comparable"]["added"] == 0


def test_runner_removes_gold_identifiers_and_other_fields(tmp_path, monkeypatch):
    file = tmp_path / "input.jsonl"
    file.write_text(json.dumps({"id": "label", "text": "a", "entities": [ent("ИМЯ")], "lang": "ru"}))
    calls = []

    def fake_run(command, check):
        calls.append(command)
        assert check and "--network" in command and "none" in command
        assert any(str(x).endswith(":/data/input:ro") for x in command)
        target = tmp_path / "run" / score.ARMS[len(calls)-1]
        (target/"text_pred.jsonl").write_text('{"id":"1","entities":[]}' + "\n")
        (target/"img_pred.jsonl").touch()

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(runner.subprocess, "check_output", lambda cmd, **kwargs: cmd[-1])
    runner.run([file], tmp_path/"run", ["first", "second"])
    assert json.loads((tmp_path/"run/input/text_input.jsonl").read_text()) == {"id": "1", "text": "a"}
    assert len(calls) == 2


def test_all_blind_documents_accounted_for():
    rows = list(score.records(blind.BASE/"unseen.jsonl"))
    reviews = blind.annotations()
    audit = blind.compare(rows, reviews)
    committed = json.loads((blind.SECOND/"blind-check.json").read_text())
    assert audit["counts"] == committed["counts"]
    assert json.loads(json.dumps(audit["disagreements"])) == committed["disagreements"]
    assert {e["type"] for e in chain.from_iterable(r["entities"] for r in rows)} == set(score.audit.LABELS)


def test_spacing_reconstruction_is_label_independent():
    text = "📨 Жду : a @ b . invalid https : / / site . invalid / x ."
    a, b = text.index("a @"), text.index(" https")
    row = spacing.transform({"text": text, "entities": [ent("EMAIL", a, b)]})
    assert row["text"] == spacing.transform({"text": text, "entities": []})["text"]
    assert row["text"] == "📨 Жду : a@b.invalid https://site.invalid/x ."
    e = row["entities"][0]
    assert row["text"][e["start"]:e["end"]] == "a@b.invalid"


def test_heldout_overlap_counts_are_consistent():
    report = json.loads((blind.SECOND/"external-overlap-final.json").read_text())
    counts = [v["counts"] for v in report["datasets"].values()]
    assert report["unique_external_texts"] == sum(c["rows"] - c["repeated_in_external"] for c in counts)
    assert sum(report["languages"].values()) == report["unique_external_texts"]
    assert all(c["documents_in_train"] == c["documents_in_any_control"] == 0 for c in counts)


def test_independent_external_counts_match_both_batches():
    check = json.loads((blind.SECOND/"independent-check.json").read_text())
    reports = json.loads((blind.audit.BASE/"cpu90-17/paired-text-final.json").read_text())["results"]
    reports.update(json.loads((blind.SECOND/"paired-text.json").read_text())["results"])
    assert set(check["exact"]) == set(reports)-{"nerel_test"}
    for name, arms in check["exact"].items():
        for arm, c in arms.items():
            obs = reports[name]["direct"][arm]
            assert obs["exact_tp"] == c["tp"]
            assert obs["micro"]["gold"] == c["tp"] + c["fn"]
            assert obs["micro"]["predicted"] == c["tp"] + c["fp"]
    coverage = check["coverage"]
    assert coverage["all"]["documents"] == coverage["ru"]["documents"] + coverage["en"]["documents"]
    assert coverage["all"]["class_count"] + len(coverage["all"]["no_direct_gold"]) == 51


def test_micro_transfer_reproduces_heldout_text_baseline():
    result = json.loads((blind.SECOND/"micro-transfer-final.json").read_text())
    report = json.loads((blind.BASE/"unseen-09-10.json").read_text())
    assert result["dataset_sha256"] == report["dataset_sha256"]
    assert result["cpu90_10"]["Q_active"] == pytest.approx(report["arms"]["candidate"]["text"]["Q_active"])
    assert result["forward_only_batch_one"]["512"]["trained"] is False
    for model in result["models"].values():
        assert model["steps"] == 4*((model["train_rows"]+63)//64)
        assert model["oracle_exact_additions"]["exact"]["fp"] == result["cpu90_10"]["exact"]["fp"]
        assert model["add_all_nonoverlapping"]["exact"]["tp"] == model["oracle_exact_additions"]["exact"]["tp"]
