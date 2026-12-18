import itertools
import unittest

import torch
from lex_run import Lex, batch, crf_loss, decode, examples, metrics


class PilotTest(unittest.TestCase):
    def test_crf_with_padding(self):
        z = torch.tensor([[[1.0, 2.0], [3.0, 1.0]], [[0.0, 1.0], [100.0, 0.0]]])
        t = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
        y = torch.tensor([[1, 0], [1, -100]])
        scores = torch.stack(
            [
                z[0, 0, i] + z[0, 1, j] + t[i, j]
                for i, j in itertools.product(range(2), repeat=2)
            ]
        )
        expected = (scores.logsumexp(0) - scores[2] + z[1, 0].logsumexp(0) - 1) / 3
        torch.testing.assert_close(crf_loss(z, y, t), expected)

    def test_roundtrip(self):
        row = {
            "text": "  Иванов  Иван",
            "entities": [{"start": 2, "end": 8, "type": "ФАМИЛИЯ"}],
        }
        for exp in (0, 1, 6):
            offsets, _, tags = next(examples([row], exp))
            pred = decode(torch.nn.functional.one_hot(tags), offsets)
            self.assertEqual(metrics([row], [pred])["macro"], 1.0)

    def test_word_cache(self):
        model = Lex(11).eval()
        rows = [{"text": "Роман Роман, Роман."}, {"text": "Роман"}]
        x, _ = batch(list(examples(rows, 11)), "cpu")
        y, _ = batch(list(examples(rows, 12)), "cpu")
        ref = model(*x)
        model.exp = 12
        torch.testing.assert_close(ref, model(*y))

    def test_partial(self):
        row = {"entities": [], "supervised": ["ИМЯ"]}
        self.assertEqual(metrics([row], [{(0, 4, "ГОРОД")}])["empty_fp"], 0)
        self.assertEqual(metrics([row], [{(0, 4, "ИМЯ")}])["empty_fp"], 1)

    def test_overlap(self):
        row = {"entities": [{"start": 0, "end": 6, "type": "ИМЯ"}]}
        result = metrics([row], [{(0, 3, "ИМЯ"), (1, 6, "ИМЯ")}])
        self.assertAlmostEqual(result["q_supported"], 2 * (5 / 6) / 3)
        self.assertEqual(result["micro"], 0)
