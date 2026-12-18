"""Synthetic-only ECON invariants. Never open corpus, annotation, or report rows."""

import copy
import json
import math
import sys
import types
from collections import Counter
from fractions import Fraction

import econ01
import econ02
import econ03
import econ04
import econ05
import econ06
import econ07
import econ08
import econ09
import econ10
import econ11
import econ12
import numpy as np
import pytest
import run_econ


@pytest.fixture
def synthetic_rows():
    rows, texts = [], {}
    for split in ("fit", "calibration", "dev", "final"):
        for i in range(6):
            identity = f"synthetic-{split}-{i}"
            row = {"id": identity, "pair_id": identity, "family_id": f"synthetic/{split}",
                   "split": split, "gold": [[5, 8, "A" if i % 2 else "B"]],
                   "predictions": {"raw_rules": [[5, 8, "A"]], "crf-70": [[5, 8, "B"]],
                                   "sparse-42": [[0, 4, "B"]], "tiny2-70": []},
                   "timings_ns": {source: (j + 1) * 1000000 for j, source in enumerate(econ03.SOURCES)}}
            rows.append(row)
            texts[identity] = "left abc right" if split == "fit" else "left abc unseenholdoutword"
    return rows, texts


@pytest.fixture
def constant_scorer():
    return {"woe": [{"values": {}, "unknown": 0.0} for _ in econ04.FEATURES],
            "coef": [0.0] * len(econ04.FEATURES), "intercept": 0.0}


def test_01_02_exhaustive_coverage_and_exact_shapley(tmp_path, monkeypatch):
    oracle = tmp_path / "oracle-union"
    oracle.mkdir()
    sources = [f"synthetic-source-{i}" for i in range(14)]
    cases = [{"span": [0, 1, "A"], "exact_sources": [sources[0]]},
             {"span": [0, 1, "A"], "exact_sources": [sources[1]]},
             {"span": [0, 1, "B"], "exact_sources": []}]
    (oracle / "cases.jsonl").write_text("\n".join(map(json.dumps, cases)) + "\n")
    (oracle / "metrics.json").write_text(json.dumps({"groups": {"all": sources}, "gold": 3, "sha256": "synthetic"}))
    monkeypatch.setattr(econ01, "BASE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["econ01.py"])
    econ01.main()
    first = json.loads((tmp_path / "econ" / "01.json").read_text())
    assert len(first["values"]) == 16384
    assert first["values"][0]["exact_count"] == 0
    assert first["values"][-1]["macro_recall"] == 0.5  # Not micro recall 2/3.
    assert first["inclusion_minimal_max_count_masks"] == [3]
    for mask, row in enumerate(first["values"]):
        assert row["mask"] == mask
        for bit in (1, 2):
            assert row["exact_count"] <= first["values"][row["mask"] | bit]["exact_count"]
    monkeypatch.setattr(econ02, "BASE", tmp_path / "econ")
    monkeypatch.setattr(sys, "argv", ["econ02.py"])
    econ02.main()
    second = json.loads((tmp_path / "econ" / "02.json").read_text())
    assert all(value["passed"] and value["residual_fraction"] == "0" for value in second["efficiency"].values())
    assert Fraction(second["shapley"][sources[0]]["exact_count_fraction"]) == 1
    assert Fraction(second["shapley"][sources[0]]["macro_recall_fraction"]) == Fraction(1, 4)
    assert Fraction(second["shapley"][sources[-1]]["exact_count_fraction"]) == 0


def test_03_whole_family_splits_and_no_pair_leakage():
    rows = [{"id": f"{d}-{f}-{p}-{side}", "pair_id": f"{d}-{f}-{p}", "family_id": f"d{d}/f{f}"}
            for d in range(10) for f in range(20) for p in range(25) for side in range(2)]
    assignment = econ03.split_families(rows)
    assert assignment == econ03.split_families(list(reversed(rows)))
    assert Counter(assignment.values()) == {"fit": 120, "calibration": 20, "dev": 30, "final": 30}
    for domain in range(10):
        assert Counter(split for family, split in assignment.items() if family.startswith(f"d{domain}/")) == econ03.SPLITS
    broken = copy.deepcopy(rows)
    broken[0]["family_id"] = "d0/f1"
    with pytest.raises(ValueError, match="pairs"):
        econ03.split_families(broken)


def test_03_unique_candidates_and_calibration_endpoints(synthetic_rows):
    rows, _ = synthetic_rows
    duplicated = copy.deepcopy(rows[0])
    duplicated["predictions"]["raw_rules"] *= 2
    duplicated["predictions"]["tiny2-70"] = [[5, 8, "A"]]
    scores, targets = econ03.candidate_samples([duplicated], "fit")
    assert len(scores) == len(targets) == 3
    assert 0.5 in scores  # A source cannot vote twice.
    metrics = econ03.calibration_metrics([0.0, 1.0], [0, 1])
    assert metrics["brier"] == metrics["ece"] == 0
    assert metrics["bins"][-1]["count"] == 1


def test_04_fit_only_and_no_gold_or_identity_features(synthetic_rows):
    rows, _ = synthetic_rows
    changed = copy.deepcopy(rows[0])
    changed.update(id="secret", family_id="secret/family", gold=[])
    assert econ04.candidate_features(changed) == econ04.candidate_features(rows[0])
    assert econ04.fit_model(rows) == econ04.fit_model([row for row in rows if row["split"] == "fit"])
    predictions = [{(5, 8, "A")}, {(0, 1, "A")}]
    metrics = econ04.evaluate([{"gold": [[5, 8, "A"]]}, {"gold": []}], predictions, ["A", "B"])
    assert metrics["exact"]["precision"] == 0.5
    assert metrics["exact"]["recall"] == 1
    assert metrics["exact"]["f1"] == pytest.approx(2 / 3)
    assert metrics["empty_fp"] == metrics["exact"]["empty_fp"] == 1
    assert metrics["Q"] == metrics["official"]["q_supported"]


def test_04_threshold_is_calibration_only(monkeypatch, synthetic_rows):
    rows, _ = synthetic_rows
    def score(row, model):
        assert row["split"] == "calibration"
        return {(5, 8, "A"): 0.8}
    monkeypatch.setattr(econ04, "score_candidates", score)
    threshold, trials = econ04.tune_threshold(rows, {}, ["A", "B"])
    assert len(trials) == 101
    assert threshold == 0.79  # Strict p>threshold, highest-threshold tie break.


def test_05_unique_intervals_fit_only_and_normalized_none(synthetic_rows):
    rows, texts = synthetic_rows
    items = econ05.interval_features(rows[0], texts[rows[0]["id"]], ["A", "B"])
    assert len(items) == 2  # A/B share one physical interval.
    assert items[5, 8]["type_votes:A"] == 0.25
    assert all("id" not in key and "family" not in key and "gold" not in key for feats in items.values() for key in feats)
    model = econ05.fit_model(rows, texts, ["A", "B"])
    assert set(model["classes"]) == {"A", "B", econ05.NONE}
    assert not any("unseenholdoutword" in name for name in model["feature_names"])
    assert model == econ05.fit_model([row for row in rows if row["split"] == "fit"], texts, ["A", "B"])
    probabilities = econ05.score_intervals(rows[0], texts[rows[0]["id"]], model)
    assert all(sum(distribution.values()) == pytest.approx(1) for distribution in probabilities.values())
    assert econ05.typed_scores({(0, 1): {"A": 0.5, "NONE": 0.5}}) == {}


def test_06_fit_feature_selection_and_one_batched_call(monkeypatch, synthetic_rows):
    from sklearn.feature_extraction import DictVectorizer

    rows, texts = synthetic_rows
    calls = []
    class FakeCatBoost:
        classes_ = np.asarray(["A", "B", "NONE"])
        def __init__(self, **params):
            assert params["thread_count"] == 4 and params["depth"] == 4 and params["iterations"] == 70
            assert params["task_type"] == "CPU" and params["random_seed"] == 42
        def fit(self, matrix, targets):
            assert matrix.shape[0] == 12 and len(targets) == 12
        def save_model(self, path, format):
            from pathlib import Path
            Path(path).write_text("{}")
        def predict_proba(self, matrix, thread_count):
            calls.append(matrix.shape[0])
            return np.tile([0.2, 0.3, 0.5], (matrix.shape[0], 1))
    monkeypatch.setitem(sys.modules, "catboost", types.SimpleNamespace(CatBoostClassifier=FakeCatBoost))
    model = econ06.fit_model(rows, texts, ["A", "B"])
    assert len(model["feature_names"]) <= 256
    assert not any("unseenholdoutword" in name for name in model["feature_names"])
    vectorizer = DictVectorizer()
    vectorizer.vocabulary_, vectorizer.feature_names_ = model["vocabulary"], model["feature_names"]
    empty = copy.deepcopy(rows[0])
    empty["predictions"] = {source: [] for source in econ03.SOURCES}
    scored = econ06.score_batch([rows[0], empty, rows[1]], texts, model, (vectorizer, FakeCatBoost(**econ06.PARAMS)))
    assert calls == [4] and len(scored) == 3 and scored[1] == {}


def test_07_group_times_conditional_is_normalized_and_fit_only(synthetic_rows):
    rows, texts = synthetic_rows
    model = econ07.fit_model(rows, texts, ["A", "B"])
    assert model == econ07.fit_model([row for row in rows if row["split"] == "fit"], texts, ["A", "B"])
    assert econ07.type_group("NONE") == "NONE"
    scored = econ07.score_batch(rows[:2], texts, model)
    assert all(sum(distribution.values()) == pytest.approx(1) for doc in scored for distribution in doc.values())
    assert not any("unseenholdoutword" in name for name in model["feature_names"])


@pytest.mark.parametrize("module", [econ05, econ06, econ07])
def test_05_06_07_thresholds_never_score_dev_or_final(module, monkeypatch, synthetic_rows):
    rows, texts = synthetic_rows
    def probabilities(row):
        assert row["split"] == "calibration"
        return {(5, 8): {"A": 0.8, "NONE": 0.2}}
    if module is econ05:
        monkeypatch.setattr(module, "score_intervals", lambda row, *args: probabilities(row))
    else:
        monkeypatch.setattr(module, "score_batch", lambda selected, *args: [probabilities(row) for row in selected])
    threshold, trials = module.tune_threshold(rows, texts, {"official51": ["A", "B"]}, pipeline=object())
    assert threshold == 0.79 and len(trials) == 101


def test_08_calibration_only_reward_masking_and_empty(synthetic_rows, constant_scorer):
    rows, _ = synthetic_rows
    full = econ08.fit_reward_model(rows, constant_scorer)
    only_calibration = [row for row in rows if row["split"] == "calibration"]
    assert full == econ08.fit_reward_model(only_calibration, constant_scorer)
    assert econ08.best_same_type_iou((0, 2, "A"), [(0, 4, "A")]) == 0.5
    assert econ08.best_same_type_iou((0, 2, "B"), [(0, 4, "A")]) == 0
    before = copy.deepcopy(rows[0])
    assert econ08.candidate_scores(rows[0], constant_scorer, []) == {}
    assert rows[0] == before
    empty = econ08.fit_reward_model(rows, constant_scorer, [])
    assert empty["calibration_candidates"] == 0
    assert econ08.predict(rows[0], constant_scorer, empty, 1.0) == set()
    assert econ08.bin_index(1.0, 10) == 9
    with pytest.raises(ValueError):
        econ08.source_subset(["not-a-source"])


def test_08_penalty_selection_is_calibration_only(monkeypatch, synthetic_rows):
    rows, _ = synthetic_rows
    def scores(row, scorer, sources):
        assert row["split"] == "calibration"
        return {(5, 8, "A"): 0.5}
    monkeypatch.setattr(econ08, "candidate_scores", scores)
    reward = {"sources": econ03.SOURCES, "bins": 1,
              "estimates": [{"expected_iou": 1.0, "fp_risk": 0.0}]}
    penalty, trials = econ08.tune_penalty(rows, {}, reward, ["A", "B"], penalties=[0.0, 1.0])
    assert penalty == 1.0 and len(trials) == 2  # Higher-penalty tie break.


def test_09_route_has_no_expensive_or_gold_features_and_counts_empty(synthetic_rows):
    rows, _ = synthetic_rows
    first = rows[0]
    changed = copy.deepcopy(first)
    changed.update(id="secret", family_id="secret/family", gold=[])
    for source in econ09.EXPENSIVE:
        changed["predictions"][source] = [[100, 200, "secret"]]
        changed["timings_ns"][source] = 999999999
    assert econ09.route_features(first) == econ09.route_features(changed)
    empty = econ08.mask_sources(first, [])
    assert econ09.route_features(empty)["empty"] == 1
    assert econ09.route([(1.0, 2.0), (0.0, 1.0)], {"mode": "utility_cpu", "cpu_price": 0.4}) == [True, False]
    with pytest.raises(ValueError, match="calibration"):
        econ09.fit_router([{"row": {"split": "dev"}}], 1.0)


def test_10_pareto_selection_and_raw_single_source_baseline(monkeypatch, synthetic_rows):
    values = [{"mask": mask, "Q": q, "cpu": {"ms_per_doc": cost}}
              for mask, q, cost in [(0, 0, 0), (1, 0.898, 1), (2, 0.9, 2), (3, 0.88, 3)]]
    assert econ10.pareto_frontier(values) == [0, 1, 2]
    selection = econ10.select_masks(values)
    assert selection["best_mask"] == 2 and selection["fastest_near_best_mask"] == 1
    assert len({econ10.mask_sources(mask) for mask in range(16)}) == 16
    rows, _ = synthetic_rows
    row = copy.deepcopy(rows[0])
    row["predictions"]["raw_rules"] = [[0, 8, "A"], [0, 4, "B"]]
    def capture(docs, predictions, labels):
        if len(predictions[0]) == 2:
            assert predictions[0] == {(0, 8, "A"), (0, 4, "B")}
        return {"Q": 0.0, "empty_fp": 0}
    monkeypatch.setattr(econ04, "evaluate", capture)
    assert len(econ10.direct_baselines([row], ["A", "B"])) == 4


def test_11_aggregate_kappa_and_unidentified_em_without_annotation_access():
    table = [[40, 10], [10, 40]]
    aggregates = {"presence_table": table, "counts": {"spans_luna": 50, "spans_sol": 50,
                  "shared_exact_spans": 40, "equal_span_set_documents": 80}}
    agreement = econ11.agreement(aggregates)
    assert agreement["exact_spans"]["f1"] == 0.8
    assert agreement["presence"]["cohen_kappa"] == pytest.approx(0.6)
    runs = [econ11.dawid_skene(table, initial) for initial in econ11.INITIALIZATIONS]
    for run in runs:
        assert math.isfinite(run["log_likelihood"])
        assert 0 < run["prevalence"] < 1
        assert run["max_observed_probability_error"] < 1e-6
        assert sum(map(sum, run["predicted_presence_probabilities"])) == pytest.approx(1)
    # Distinct latent solutions can explain the same observed two-rater table.
    assert max(run["prevalence"] for run in runs) - min(run["prevalence"] for run in runs) > 1e-3


def test_11_packet_api_extended_schema_complete_batches_only(tmp_path, monkeypatch):
    base = tmp_path / "synthetic"
    folder = base / "dual-v2"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps([{"batch": str(i)} for i in range(176)]))
    fake = types.SimpleNamespace(OUT="unchanged", extended_schema=lambda: {"A": {}, "B": {}})
    def packet(meta):
        assert fake.OUT == folder
        return {1: "synthetic text"}
    def answers(meta, role, rows, labels):
        assert labels == ["A", "B"]
        return {1: {"entities": [], "review": ""}}
    fake.packet, fake.answers = packet, answers
    monkeypatch.setitem(sys.modules, "dual_label", fake)
    monkeypatch.setattr(econ11, "BASE", base)
    aggregate = econ11.collect_aggregates()
    assert aggregate["batches"] == aggregate["counts"]["paired_documents"] == 176
    assert fake.OUT == "unchanged"
    fake.answers = lambda *args, **kwargs: {}
    with pytest.raises(ValueError, match="partial"):
        econ11.collect_aggregates()
    assert fake.OUT == "unchanged"


@pytest.mark.parametrize("weights", [
    {}, {(0, 1, "A"): -1.0}, {(0, 1, "A"): 0.0},
    {(0, 1, "A"): 0.4, (1, 2, "A"): 0.5, (0, 2, "B"): 0.8},
    {(0, 2, "A"): 0.6, (0, 2, "B"): 0.6, (2, 3, "A"): 0.2},
])
def test_12_milp_wis_identical_constraints_and_objectives(weights):
    result = econ12.compare_weights(weights)
    assert econ12.feasible(result["wis"]) and econ12.feasible(result["milp"])
    assert result["absolute_gap"] <= econ12.ABS_TOL
    assert result["wis_objective"] >= 0


def test_12_nontrivial_overlap_fixture():
    fixture = econ12.overlap_fixture()
    assert fixture["wis_objective"] == pytest.approx(1.4)
    assert (0, 6, "A") not in fixture["wis"]


def test_final_fingerprints_ignore_metric_appends_but_detect_model_changes():
    report = {"cache_sha256": "synthetic", "model": {"coef": [1]}, "threshold": 0.5,
              "official51": ["A"], "final": {"status": "withheld"}}
    original = run_econ.inference_fingerprint(4, report)
    changed = copy.deepcopy(report)
    changed.update(final={"Q": 0.9}, scorer_sha256="new-full-report-hash")
    assert run_econ.inference_fingerprint(4, changed) == original
    changed["model"]["coef"] = [2]
    assert run_econ.inference_fingerprint(4, changed) != original
    assert run_econ.STEPS == (3, 4, 5, 6, 7, 8, 9, 10, 12)


def test_final_preflight_checks_embedded_versions_without_mutable_report_hashes():
    reports = {}
    for number, fields in run_econ.INFERENCE_FIELDS.items():
        reports[number] = {field: {} for field in fields}
        reports[number]["cache_sha256"] = "synthetic"
        if number in (5, 6, 7):
            reports[number]["text_sha256"] = "synthetic-text"
    reports[8]["scorer"] = reports[4]["model"]
    reports[8]["official51"] = reports[4]["official51"]
    decoder = {key: reports[8][key] for key in ("scorer", "reward_model", "penalty", "official51")}
    for number in (9, 10, 12):
        reports[number]["decoder"] = copy.deepcopy(decoder)
    assert len(run_econ.validate_final_reports(reports, "synthetic")) == 9
    reports[9]["decoder"]["penalty"] = 999
    with pytest.raises(ValueError, match="different ECON-08"):
        run_econ.validate_final_reports(reports, "synthetic")
