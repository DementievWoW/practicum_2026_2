import unittest

import torch
from micro_full import DeviceBatches
from micro_full_eval import OFFICIAL, calibrate


class FullStudyTests(unittest.TestCase):
    def test_device_batches_preserve_order_and_tail(self):
        blocks = [(torch.arange(64),), (torch.tensor([64]),)]
        batches = DeviceBatches(blocks, 'cpu')
        self.assertEqual(len(batches), 2)
        torch.testing.assert_close(batches[1][0], blocks[1][0])
        torch.testing.assert_close(batches[0][0], blocks[0][0])

    def test_no_gain_abstains(self):
        result = calibrate([{'entities': []}], [(set(), {(0, 1, OFFICIAL[0]): .99})])
        self.assertEqual(result['threshold'], 1.0)

    def test_budget_rejects_high_recall_with_excess_errors(self):
        span = (0, 1, OFFICIAL[0])
        gold = {'entities': [{'start': 0, 'end': 1, 'type': OFFICIAL[0]}]}
        rows = [gold] + [{'entities': []} for _ in range(11)]
        result = calibrate(rows, [(set(), {span: .9}) for _ in rows])
        self.assertEqual(result['threshold'], 1.0)
        self.assertEqual(result['grid'][0.0]['FP'], 11)
