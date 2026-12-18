import unittest

import torch
from tcn import TCN, collate


class TCNTest(unittest.TestCase):
    def test_logits_offsets_and_padding(self):
        model = TCN(48).eval()
        short = "A\r\n🧪 имя"
        long = "Longer text with spaces."
        with torch.no_grad():
            alone = model(*collate([short]))
            together = model(*collate([short, long]))
        self.assertEqual(alone.shape, (1, len(short), 31))
        torch.testing.assert_close(alone[0], together[0, :len(short)])

    def test_backward_all_widths(self):
        for width in (48, 96, 192, 384):
            model = TCN(width)
            output = model(*collate(["имя Mira", ""]))
            output.square().mean().backward()
            self.assertTrue(torch.isfinite(model.head[-1].weight.grad).all())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
