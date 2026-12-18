import unittest

from lex51_run import Evidence, read_classes, resolve
from lex_run import metrics
from pii_rules import Candidate


class Lex51Test(unittest.TestCase):
    def test_inventory_and_structured_metric(self):
        labels = read_classes()
        self.assertEqual(len(labels), 51)
        result = metrics(
            [{"entities": [{"start": 0, "end": 4, "type": "ЛОГИН"}]}],
            [{(0, 4, "ЛОГИН")}],
            labels,
        )
        self.assertEqual(result["q_supported"], 1)

    def test_arbiter_preserves_structural_rules(self):
        fixed = (0, 4, "ЛОГИН")
        base = (6, 12, "ФАМИЛИЯ")
        alternate = (6, 10, "ФАМИЛИЯ")
        ev = Evidence(
            {key: Candidate(*key, "rule") for key in (fixed, base)},
            {(0, 4, "ИМЯ"), alternate},
        )
        locked, keys = ev.contenders()
        self.assertEqual(locked, {fixed})
        self.assertEqual(set(keys), {base, alternate})
        self.assertEqual(ev.hybrid(), {fixed, base})
        self.assertEqual(resolve(locked, keys, [0.8, 0.6], 0.7), {fixed, alternate})
