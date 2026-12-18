"""Synthetic offline tests; no control text or checkpoint weights are read."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import full_disputes_eval as ev


class Tokenizer:
    pad_token_id, cls_token_id, sep_token_id = 0, 1, 2

    def convert_tokens_to_ids(self, markers):
        return [3, 4]

    def __call__(self, segments, **kwargs):
        return {"input_ids": [[5 + ord(c) % 20 for c in s] for s in segments]}


class DisputesTest(unittest.TestCase):
    def setUp(self):
        self.old, self.new, self.free = (0, 3, "A"), (0, 3, "B"), (4, 6, "B")
        self.config = {"route": "conflict", "addition_threshold": .7,
                       "conflict_threshold": .95, "margin": .5}
        self.records = {self.old: {"evidence": {"hypothesis:toy": -1}},
                        self.new: {"evidence": {"hypothesis:toy": 1, "e8": 1}},
                        self.free: {"evidence": {}}}

    def test_training_encoding_marker_truncation_and_feature_order(self):
        tokenizer = Tokenizer()
        row = {"text": "abcdefgh[C]ijklmnopqrstuvwxyz[/C]12345678", "type": "A",
               "evidence": {"negative": -1, "positive": 1, "unknown": 2}}
        cfg = ev.training.Config(length=16)
        schema = {"types": {"A": 0, "B": 1}, "evidence": {"negative": 0, "positive": 1}}
        ids, mask, start, end, extra = ev.encode([row], tokenizer, cfg, schema)
        pieces = tokenizer(["abcdefgh", "ijklmnopqrstuvwxyz", "12345678"])["input_ids"]
        seq, a, b = ev.training.marked_ids(*pieces, tokenizer, 16)
        self.assertEqual(ids[0].tolist(), seq)
        self.assertEqual((start.item(), end.item()), (a, b))
        self.assertEqual(ids[0, a].item(), 3)
        self.assertEqual(ids[0, b].item(), 4)
        self.assertTrue(mask.all())
        self.assertEqual(extra.tolist(), [[1, 0, -1, 1]])

    def test_padding_and_no_evidence(self):
        cfg = ev.training.Config(evidence=False)
        result = ev.encode([{"text": "[C]x[/C]", "type": "A", "evidence": {"x": 1}}],
                           Tokenizer(), cfg, {"types": {"A": 0}, "evidence": {}})
        self.assertEqual(result[0].shape, (1, 8))
        self.assertEqual(result[1].sum().item(), 5)
        self.assertEqual(result[-1].tolist(), [[1]])

    def test_exact_parity_with_training_encode_fit(self):
        rows = [
            {"text": "left[C]target[/C]right", "type": "A", "evidence": {"x": -1}, "y": 1},
            {"text": "[C]short[/C]", "type": "B", "evidence": {"z": 2}, "y": 0},
        ]
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(ev.training, "POS", 1), patch.object(ev.training, "NEG", 1):
            path = Path(temp) / "fit.jsonl"
            path.write_text("\n".join(ev.json.dumps(r) for r in rows) + "\n")
            tokenizer, cfg = Tokenizer(), ev.training.Config(length=32)
            (ids, bounds, kinds, evidence, _), schema = ev.training.encode_fit(path, tokenizer, cfg)
            actual = ev.encode(rows, tokenizer, cfg, schema)
        width = actual[0].shape[1]
        self.assertEqual(actual[0].tolist(), ids[:, :width].tolist())
        self.assertEqual(actual[1].sum(1).tolist(), bounds[:, 0].tolist())
        self.assertEqual(actual[2].tolist(), bounds[:, 1].tolist())
        self.assertEqual(actual[3].tolist(), bounds[:, 2].tolist())
        expected_extra = torch.cat((torch.nn.functional.one_hot(torch.tensor(kinds).long(), 2),
                                    torch.tensor(evidence)), dim=1)
        self.assertTrue(torch.equal(actual[4], expected_extra))

    def test_ambiguous_markers_and_nonfinite_evidence_rejected(self):
        schema = {"types": {"A": 0}, "evidence": {"x": 0}}
        for text in ("unmarked", "[C][/C]", "[C]x[C]y[/C]"):
            with self.assertRaises(ValueError):
                ev.encode([{"text": text, "type": "A"}], Tokenizer(), ev.training.Config(), schema)
        with self.assertRaises(ValueError):
            ev.encode([{"text": "[C]x[/C]", "type": "A", "evidence": {"x": float("nan")}}],
                      Tokenizer(), ev.training.Config(), schema)

    def test_protected_never_rejects_strong_base(self):
        scores = {self.old: 0, self.new: 1, self.free: .8}
        config = {**self.config, "route": "protected"}
        self.assertEqual(ev.decode({self.old}, scores, self.records, config), {self.old, self.free})

    def test_compelling_exact_retyping(self):
        self.assertEqual(ev.decode({self.old}, {self.old: .1, self.new: .99}, self.records,
                                   self.config), {self.new})

    def test_rejection_alone_is_never_deletion(self):
        for scores in ({self.old: 0}, {}, {self.old: .1, self.new: .95},
                       {self.old: .21, self.new: .99}):
            self.assertEqual(ev.decode({self.old}, scores, self.records, self.config), {self.old})

    def test_retyping_requires_actual_eligible_competitor(self):
        for evidence in ({"e8": 1}, {"hypothesis:toy": 1}, {"e8": 1, "hypothesis:toy": -1}):
            records = {**self.records, self.new: {"evidence": evidence}}
            self.assertEqual(ev.decode({self.old}, {self.old: .1, self.new: .99}, records,
                                       self.config), {self.old})
        records = {**self.records, self.old: {"evidence": {}}}
        self.assertEqual(ev.decode({self.old}, {self.old: .1, self.new: .99}, records,
                                   self.config), {self.old})

    def test_offset_changes_and_multiple_incumbents_cannot_retype(self):
        wider = (0, 4, "B")
        records = {**self.records, wider: self.records[self.new]}
        self.assertEqual(ev.decode({self.old}, {self.old: .1, wider: 1}, records,
                                   self.config), {self.old})
        second = (2, 3, "C")
        self.assertEqual(ev.decode({self.old, second}, {self.old: .1, self.new: 1},
                                   self.records, self.config), {self.old, second})

    def test_strict_addition_threshold_and_base_abstention(self):
        self.assertEqual(ev.decode({self.old}, {self.free: .7}, self.records, self.config), {self.old})
        self.assertEqual(ev.decode({self.old}, {self.new: 1}, {}, {"route": "base"}), {self.old})

    def test_selection_q_fp_budget_and_conflict_compelling_gate(self):
        def point(q, fp, harmed=0):
            return {"Q51": q, "FP": fp, "vs_baseline": {"harmed": harmed}}
        base = point(.5, 10)
        reports = {"protected": point(.51, 20), "conflict": point(.511, 20)}
        self.assertEqual(ev.select_route(base, reports)[0], "protected")
        reports["conflict"] = point(.52, 20)
        self.assertEqual(ev.select_route(base, reports)[0], "conflict")
        reports["conflict"] = point(.52, 20, 1)
        self.assertEqual(ev.select_route(base, reports)[0], "protected")
        reports = {"protected": point(.6, 21), "conflict": point(.7, 22)}
        self.assertEqual(ev.select_route(base, reports)[0], "base")
        reports = {"protected": point(.5, 9), "conflict": point(.5, 9)}
        self.assertEqual(ev.select_route(base, reports)[0], "base")

    def test_metrics_harm_improvement_and_candidate_coverage(self):
        rows = [{"text": "abcdef", "entities": [{"start": 0, "end": 3, "type": "B"}]}]
        result = ev.summarize(rows, [{self.new}], [{self.old}], ("A", "B"), [{self.new: .99}])
        self.assertEqual(result["exact_f1"], 1)
        self.assertEqual(result["Q51"], .5)
        self.assertEqual(result["vs_baseline"], dict(harmed=0, improved=1, changed=1, lost_tp=0, gained_tp=1))
        self.assertEqual(result["coverage"]["recoverable_missing_gold"], 1)

    def test_pipeline_uses_training_examples_verbatim(self):
        pipeline = object.__new__(ev.Pipeline)
        pipeline.labels, pipeline.engine = ("A", "B"), object()
        pipeline.baseline = Mock(return_value={self.old})
        examples = [(self.new, self.records[self.new])]
        scorer = Mock(return_value={self.new: .99})
        with patch.object(ev.data, "examples", return_value=iter(examples)) as generator:
            base, scores, records = pipeline.prepare("abcdef", scorer)
        generator.assert_called_once_with("abcdef", pipeline.engine)
        scorer.assert_called_once_with(examples)
        self.assertEqual((base, scores, records), ({self.old}, {self.new: .99}, dict(examples)))

    def test_full_route_timing_does_not_use_calibration_cache(self):
        rows = [{"text": "abcdef", "entities": []}]
        pipeline = SimpleNamespace(predict=Mock(return_value=({self.old}, (set(), {}))))
        report = ev.measure(rows, pipeline, None, {"route": "base"}, ("A",), [set()])
        self.assertEqual(pipeline.predict.call_count, 2)
        self.assertEqual(report["latency"]["samples"], 1)
        self.assertFalse(report["latency"]["cached"])
        self.assertTrue(report["latency"]["full_route"])

    def test_calibration_returns_no_fp_budget_violation(self):
        rows = [{"text": "abcdef", "entities": []}]
        cache = [(set(), {self.free: .99}, self.records)]
        with patch.dict(ev.POLICY, {"extra_fp": 0}):
            configs, _ = ev.calibrate(rows, cache, ("A", "B"))
            for cfg in configs.values():
                self.assertEqual(ev.cached_report(rows, cache, ("A", "B"), cfg)["FP"], 0)

    def test_checkpoint_checksum_rejected_before_deserialization(self):
        with patch.object(ev.training, "checkpoint_sha", return_value="bad"), \
             patch.object(torch, "load") as load:
            with self.assertRaises(ValueError):
                ev.Scorer("tiny2")
            load.assert_not_called()

    def test_extra_requires_frozen_artifact_and_never_calibrates(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(ev, "BASE", Path(temp)), \
             patch.object(ev, "fingerprints", return_value={}), \
             patch.object(ev.scraber80, "inventory", return_value=(("A",), ("A",))), \
             patch.object(torch, "set_num_interop_threads"), \
             patch.object(ev, "calibrate") as calibrate:
            args = SimpleNamespace(extra=Path(temp) / "extra.jsonl", output=Path(temp) / "report.json")
            with self.assertRaises(FileNotFoundError):
                ev.run(args)
            calibrate.assert_not_called()

    def test_freeze_is_persisted_before_blind_and_extra_never_reselects(self):
        point = {"Q51": .5, "FP": 0, "vs_baseline": {"harmed": 0}}
        configs = {"protected": {"route": "protected", "addition_threshold": 1},
                   "conflict": {**self.config, "conflict_threshold": 1}}
        fake_results = {"baseline": point, **{name: {r: dict(point) for r in ev.ROUTES} for name in ev.MODELS}}
        row = {"id": "synthetic", "family_id": "synthetic", "text": "abcd", "entities": []}
        hashes = {f"{s}.jsonl": s for s in ("cal", "dev", "blind")}
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(ev, "BASE", Path(temp)), \
             patch.object(ev, "fingerprints", return_value=hashes), \
             patch.object(ev.scraber80, "inventory", return_value=(("A",), ("A",))), \
             patch.object(torch, "set_num_interop_threads"), \
             patch.object(ev, "Scorer", return_value=SimpleNamespace(tokenizer_sha256="tok")), \
             patch.object(ev, "Pipeline", return_value=SimpleNamespace(prepare=Mock(return_value=()))), \
             patch.object(ev, "calibrate", return_value=(configs, {})) as calibrate, \
             patch.object(ev, "select_route", return_value=("base", {"base": True})) as select, \
             patch.object(ev, "evaluate_split", side_effect=lambda *a: ev.json.loads(ev.json.dumps(fake_results))), \
             patch.object(ev.c200, "audit_splits"), patch.object(ev.c200, "audit_keys"), \
             patch.object(ev.c200, "split_keys", return_value={"ID": [], "family": [], "text": []}):
            def load(path, labels):
                if path.stem == "blind":
                    self.assertTrue((Path(temp) / "frozen-disputes.json").exists())
                    self.assertEqual(select.call_count, 2)
                return [row] * 406
            args = SimpleNamespace(extra=None, output=Path(temp) / "report.json")
            with patch.object(ev.c200, "load_rows", side_effect=load):
                ev.run(args)
            before = (Path(temp) / "frozen-disputes.json").read_bytes()
            calibrate.reset_mock()
            select.reset_mock()
            args.extra, args.output = Path(temp) / "extra.jsonl", Path(temp) / "extra-report.json"
            args.extra.write_text(ev.json.dumps(row) + "\n")
            with patch.object(ev.c200, "load_rows", return_value=[row]):
                ev.run(args)
            calibrate.assert_not_called()
            select.assert_not_called()
            self.assertEqual(before, (Path(temp) / "frozen-disputes.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
