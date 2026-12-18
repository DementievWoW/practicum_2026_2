"""Synthetic-only checks of the E4 training runner."""

import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cycle_bert as bert
import roadmap_train as rt


def row(key, text, family=None, label=None):
    result = {"id": key, "text": text, "entities": []}
    if family:
        result.update(type=label, family_id=family)
    if label:
        result["entities"].append({"start": 0, "end": 1, "type": label})
    return result


class Tokenizer:
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0
    model_max_length = 32
    is_fast = True

    def num_special_tokens_to_add(self, pair):
        return 2

    def __call__(self, text, *, truncation, **kwargs):
        assert not truncation
        return SimpleNamespace(input_ids=[3] * len(text),
                               offset_mapping=[(i, i + 1) for i in range(len(text))])


class RoadmapTrainTest(unittest.TestCase):
    def test_overlap_filter(self):
        old = row("old", "Example")
        general = [row("g1", "EXAM PLE", "general"), row("g2", "another", "shared"),
                   row("g3", "unique", "g3")]
        targeted = [row("t1", "different", "shared")]
        counts = {source: {} for source in rt.SOURCES}
        pools = rt.overlap_filter({"cycle": {"old": old}},
                                  {"cycle": [], "general": general, "targeted": targeted}, counts)
        self.assertEqual(pools, {"cycle": [], "general": general[2:], "targeted": []})
        self.assertEqual(counts["general"]["cross_source_exact"], 1)
        self.assertEqual(counts["targeted"]["cross_source_family"], 1)

    def test_single_window_and_minimum(self):
        counts = {}
        pool = rt.encode_pool([row("a", "abc", label="X"), row("b", "abcd", label="X")],
                              Tokenizer(), {"X": 1}, 5, 42, counts)
        self.assertEqual(counts["over_token_budget"], 1)
        self.assertEqual(pool[0].window[1], [bert.IGNORE, 1, 0, 0, bert.IGNORE])
        with self.assertRaisesRegex(ValueError, "at least 500"):
            rt.select({key: pool for key in rt.SOURCES}, ["X"], 8000, 32, 42)

    def test_synthetic_matched_fit(self):
        names = [f"TYPE_{i}" for i in range(70)]
        repo, options = bert._options("tiny2")
        config = bert.AutoConfig.for_model("bert", vocab_size=8, hidden_size=8, num_hidden_layers=1,
                                           num_attention_heads=1, intermediate_size=16,
                                           max_position_embeddings=32, **bert._tag_maps(names))
        with tempfile.TemporaryDirectory() as directory:
            ner = Path(directory) / "experiments/ner"
            cycle, pilot = ner / "cycle", ner / "pilot"
            initial = cycle / "bert/tiny2-70"
            (cycle / "data").mkdir(parents=True)
            initial.mkdir(parents=True)
            pilot.mkdir()
            old = [row(f"c{i}", f"old{i}", label=names[i % 70]) for i in range(550)]
            pilot_rows = {arm: [row(f"{arm}{i}", f"{arm}{i}", arm, names[i % 70])
                                for i in range(260)] for arm in rt.ARMS[1:]}
            old_data = b"".join(map(rt.json_bytes, old))
            (cycle / "data/train.jsonl").write_bytes(old_data)
            (cycle / "data/labels.json").write_bytes(rt.json_bytes(dict(enumerate(names, 1))))
            (initial / "metadata.json").write_bytes(rt.json_bytes({
                "format_version": 1, "model": "tiny2", "repo": repo, "revision": options["revision"],
                "labels": names, "train_sha256": rt.sha256(old_data),
            }))
            state = bert.AutoModelForTokenClassification.from_config(config).state_dict()
            bert.torch.save(state, initial / "weights.pt")
            hashes = {}
            for arm, rows in pilot_rows.items():
                data = b"".join(map(rt.json_bytes, rows))
                (pilot / f"{arm}.jsonl").write_bytes(data)
                hashes[arm] = rt.sha256(data)
            audit, out = pilot / "audit.json", ner / "output"
            audit.write_bytes(rt.json_bytes({"pilot_sha256": hashes, "excluded_train_ids": ["c0"]}))
            args = ["--audit", str(audit), "--out", str(out), "--device", "cpu", "--epochs", "1",
                    "--max-length", "16", "--batch-size", "128"]
            with patch.multiple(rt, NER=ner, CYCLE=cycle, PILOT=pilot, INITIAL=initial), \
                    patch.object(bert.AutoConfig, "from_pretrained", return_value=config), \
                    patch.object(bert.AutoTokenizer, "from_pretrained", return_value=Tokenizer()), \
                    redirect_stdout(io.StringIO()) as stdout:
                rt.main([*args, "--plan-only"])
                plan = json.loads(stdout.getvalue())
                self.assertFalse(out.exists())
                rt.main(args)
                audit.write_bytes(rt.json_bytes({"pilot_sha256": dict(hashes, targeted="bad"),
                                                "excluded_train_ids": []}))
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    rt.main([*args, "--plan-only"])
            manifest = json.loads((out / "manifest.json").read_bytes())
            self.assertEqual(manifest["rows_per_arm"], 512)
            self.assertEqual(manifest["sources"]["cycle"]["audit_excluded"], 1)
            self.assertEqual(plan["expected_updates_per_arm"], 4)
            for arm in rt.ARMS:
                metadata = json.loads((out / arm / "tiny2-70/metadata.json").read_bytes())
                self.assertEqual(metadata["train_sha256"], plan["arms"][arm]["train_sha256"])
                self.assertEqual(metadata["initial_weights_sha256"], manifest["start"]["weights_sha256"])
                self.assertEqual(metadata["labels"], names)
                self.assertEqual(metadata["updates"], 4)
                self.assertEqual(metadata["rows_seen"], 512)
                self.assertEqual(metadata["truncated_rows"], 0)
                self.assertEqual(len(Counter(metadata["train_mentions_per_type"])), 70)
                weight_path = out / arm / "tiny2-70/weights.pt"
                self.assertEqual(metadata["weights_sha256"], rt.file_sha256(weight_path))
                weights = bert.torch.load(weight_path, weights_only=True)
                self.assertTrue(any(not bert.torch.equal(weights[key], value) for key, value in state.items()))


if __name__ == "__main__":
    unittest.main()
