"""Synthetic unit tests and an offline two-row pretrained BERT smoke test."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import objection_models as m


def toy_rows():
    text = "field [C] Alice [/C] signed"
    return [{"text": text, "type": kind, "evidence": {"score": score}, "y": y}
            for _ in range(4) for kind, score, y in
            [("PERSON", 1., 1), ("ORG", 0., 0)]]


class ObjectionModelsTest(unittest.TestCase):
    def test_logit_roundtrip_duplicates_type_and_no_gold_inputs(self):
        rows = toy_rows()
        with tempfile.TemporaryDirectory() as out:
            predict = m.fit(rows, "logit_context", out)
            scores = predict(rows)
            self.assertEqual(scores.shape, (len(rows),))
            self.assertTrue(np.all((scores > 0) & (scores < 1)))
            self.assertTrue(scores[0] > scores[1])
            np.testing.assert_array_equal(scores, m.load("logit_context", out)(rows))
            inference = [{k: v for k, v in row.items() if k != "y"} for row in rows]
            np.testing.assert_array_equal(scores, predict(inference))
            np.testing.assert_array_equal(scores, predict([dict(r, y=1-r["y"], gold=999)
                                                          for r in rows]))
            self.assertEqual(predict([]).shape, (0,))
            metadata = json.loads((Path(out)/"logit_context"/"metadata.json").read_text())
            self.assertEqual(metadata["rows"], len(rows))
            m.fit(rows, "logit_other", out)
            np.testing.assert_array_equal(scores, m.load("logit_other", out)(rows))

    def test_evidence_alone_is_learned_and_schema_is_fixed(self):
        rows = [dict(r, type="PERSON") for r in toy_rows()]
        with tempfile.TemporaryDirectory() as out:
            predict = m.fit(rows, "logit", out)
            self.assertGreater(predict(rows)[0], predict(rows)[1])
            self.assertEqual(predict([dict(rows[1], evidence={})])[0], predict(rows)[1])
            np.testing.assert_array_equal(predict(rows), predict([
                dict(r, evidence=dict(r["evidence"], unknown=100.)) for r in rows]))
            schema = json.loads((Path(out)/"logit"/"vectorizer.json").read_text())
            self.assertEqual(schema["keys"], ["score"])

    def test_context_is_conditioned_on_hypothesis(self):
        rows = toy_rows()
        words = m._words(rows[0])
        self.assertIn("w=alice", words)
        self.assertIn("w=field [c]", words)
        self.assertIn("type=PERSON|w=alice", words)
        self.assertNotEqual(words, m._words(rows[1]))
        with tempfile.TemporaryDirectory() as out:
            predict = m.fit([dict(r, evidence={}) for r in rows], "logit", out)
            same_evidence = [dict(r, evidence={}) for r in rows]
            self.assertGreater(predict(same_evidence)[0], predict(same_evidence)[1])

    def test_bert_head_fuses_cls_candidate_and_evidence(self):
        import torch
        from types import SimpleNamespace

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=1)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

        with torch.random.fork_rng(devices=[]):
            model = m._bert_model(Encoder(), 1)
        with torch.no_grad():
            model.head.weight.fill_(1.)
            model.head.bias.zero_()
        logits = model(input_ids=torch.tensor([[2, 4, 8, 100], [2, 4, 8, 100]]),
                       attention_mask=torch.ones(2, 4),
                       focus=torch.tensor([[0., 1., 1., 0.], [0., 1., 1., 0.]]),
                       evidence=torch.tensor([[0.], [3.]]))
        self.assertEqual(logits.tolist(), [8., 11.])

    def test_validation(self):
        with tempfile.TemporaryDirectory() as out:
            for arm in ("other", "logit/../escape", "bert/child"):
                with self.assertRaises(ValueError):
                    m.fit(toy_rows(), arm, out)
            for rows in ([], [dict(toy_rows()[0], text="no candidate")],
                         [dict(toy_rows()[0], text="[/C] wrong [C]")],
                         [dict(toy_rows()[0], evidence={"x": float("nan")})],
                         [dict(toy_rows()[0], y=2)], [toy_rows()[0]]):
                with self.assertRaises(ValueError):
                    m.fit(rows, "logit", out)


class OfflineBertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoConfig, AutoTokenizer

        repo, revision = m._checkpoint()
        try:
            cls.tokenizer = AutoTokenizer.from_pretrained(
                repo, revision=revision, local_files_only=True, token=False)
            AutoConfig.from_pretrained(repo, revision=revision, local_files_only=True, token=False)
        except OSError as exc:
            raise unittest.SkipTest(f"pinned offline checkpoint not cached: {exc}")
        cls.tokenizer.add_special_tokens({"additional_special_tokens": ["[C]", "[/C]"]})

    def test_candidate_crop_and_overlong_candidate(self):
        tokenizer = self.tokenizer
        for text in ("word " * 500 + "[C] Alice [/C] end",
                     "start [C] Alice [/C] " + "word " * 500,
                     "word " * 300 + "[C] Alice [/C] " + "word " * 300):
            row = dict(toy_rows()[0], text=text)
            ids, focus = m._encode(row, tokenizer, 32)
            self.assertLessEqual(len(ids), 32)
            marked = [i for i, flag in zip(ids, focus) if flag]
            self.assertEqual(marked[0], tokenizer.convert_tokens_to_ids("[C]"))
            self.assertEqual(marked[-1], tokenizer.convert_tokens_to_ids("[/C]"))
            self.assertIn("alice", tokenizer.decode(marked).lower())
        with self.assertRaises(ValueError):
            m._encode(dict(toy_rows()[0], text="[C] " + "word " * 80 + "[/C]"), tokenizer, 32)

    def test_real_pretrained_finetune_roundtrip_and_matched_arms(self):
        import torch
        from transformers import AutoModel

        repo, revision = m._checkpoint()
        try:
            initial = AutoModel.from_pretrained(repo, revision=revision, local_files_only=True,
                                                use_safetensors=True, token=False)
        except OSError as exc:
            self.skipTest(f"pinned offline weights not cached: {exc}")
        rows = toy_rows()[:2]
        old_threads = torch.get_num_threads()
        rng = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as out:
            predict = m.fit(rows, "bert_a", out, max_length=32)
            self.assertEqual(torch.get_num_threads(), old_threads)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            scores = predict(rows)
            self.assertTrue(np.all(np.isfinite(scores) & (scores > 0) & (scores < 1)))
            np.testing.assert_array_equal(scores, m.load("bert_a", out)(rows))
            np.testing.assert_array_equal(scores, predict([dict(r, y=1-r["y"]) for r in rows]))
            np.testing.assert_array_equal(scores, predict([
                {k: v for k, v in r.items() if k != "y"} for r in rows]))
            np.testing.assert_array_equal(scores[::-1], predict(rows[::-1]))
            np.testing.assert_array_equal([scores[0], scores[0]], predict([rows[0], rows[0]]))
            self.assertEqual(predict([]).shape, (0,))
            m.fit(rows, "bert_b", out, max_length=32)
            np.testing.assert_array_equal(scores, m.load("bert_b", out)(rows))
            root = Path(out)/"bert_a"
            weights = torch.load(root/"weights.pt", map_location="cpu", weights_only=True)
            key = "embeddings.word_embeddings.weight"
            self.assertFalse(torch.equal(initial.state_dict()[key],
                                         weights["encoder." + key][:len(initial.get_input_embeddings().weight)]))
            key = "encoder.layer.0.attention.self.query.weight"
            self.assertFalse(torch.equal(initial.state_dict()[key], weights["encoder." + key]))
            self.assertEqual(weights["head.weight"].shape[1], 2 * initial.config.hidden_size + 1)
            metadata = json.loads((root/"metadata.json").read_text())
            self.assertEqual((metadata["repo"], metadata["revision"]), (repo, revision))
            self.assertEqual(metadata["epochs"], 3)


if __name__ == "__main__":
    unittest.main()
