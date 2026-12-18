import unittest
from types import SimpleNamespace

import torch

from cycle_bert import IGNORE, _batch, _decode, _targets, _windows


class CycleBertTest(unittest.TestCase):
    def test_selected_types_and_half_open_offsets(self):
        text = "\u0410da Park!"
        offsets = [(0, 1), (1, 3), (4, 8), (8, 9)]
        entities = [
            {"start": 0, "end": 8, "type": "PERSON"},
            {"start": 0, "end": 3, "type": "NESTED"},
            {"start": 8, "end": 9, "type": "EXCLUDED"},
        ]
        tags = _targets(text, offsets, entities, {"PERSON": 1, "NESTED": 3})
        self.assertEqual(tags, [1, 2, 2, 0])
        self.assertEqual(_decode(offsets, tags, ["PERSON", "NESTED"]), {(0, 8, "PERSON")})

    def test_window_split_and_padding_preserve_tags(self):
        tokenizer = SimpleNamespace(cls_token_id=101, sep_token_id=102)
        windows = list(_windows([9, 8, 7, 6], tokenizer, 5, [0, 1, 2, 2]))
        batch = _batch(windows, 0, 5, torch.device("cpu"))
        self.assertEqual(batch["input_ids"].tolist(), [[101, 9, 8, 7, 102], [101, 6, 102, 0, 0]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        self.assertEqual(batch["labels"].tolist(), [[IGNORE, 0, 1, 2, IGNORE],
                                                   [IGNORE, 2, IGNORE, IGNORE, IGNORE]])

    def test_decoder_repairs_orphan_and_mismatched_inside_tags(self):
        spans = _decode([(0, 1), (2, 3), (3, 4), (5, 6)], [2, 4, 4, 3], ["A", "B"])
        self.assertEqual(spans, {(0, 1, "A"), (2, 4, "B"), (5, 6, "B")})
