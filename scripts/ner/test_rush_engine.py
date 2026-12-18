import unittest

from rush_engine import select


class RushEngineTest(unittest.TestCase):
    def test_preserves_all_rules_even_when_they_overlap(self):
        rules = {(0, 5, 'NAME'), (3, 8, 'ADDRESS')}
        expected = rules.copy()
        self.assertSetEqual(select(rules, {}, 0.5), expected)

    def test_filters_rule_conflicts_before_interval_scheduling(self):
        rule = (0, 4, 'NAME')
        blocked = (2, 8, 'ADDRESS')
        free = (6, 10, 'PHONE')
        # If blocked entered WIS, it would beat free and then be discarded.
        self.assertSetEqual(
            select({rule}, {blocked: 0.95, free: 0.8}, 0.5), {rule, free}
        )

    def test_allows_touching_intervals(self):
        rule = (0, 4, 'NAME')
        first = (4, 8, 'PHONE')
        second = (8, 12, 'ADDRESS')
        self.assertSetEqual(
            select({rule}, {first: 0.8, second: 0.9}, 0.5),
            {rule, first, second},
        )

    def test_empty_document(self):
        self.assertSetEqual(select(set(), {}, 0.5), set())

    def test_maximizes_total_weight_of_nonoverlapping_intervals(self):
        wide = (0, 10, 'ADDRESS')
        left = (1, 4, 'NAME')
        right = (6, 9, 'PHONE')
        self.assertSetEqual(
            select(set(), {wide: 0.95, left: 0.8, right: 0.7}, 0.5),
            {left, right},
        )

    def test_does_not_mutate_arguments(self):
        rules = {(0, 4, 'NAME')}
        extra = {(2, 6, 'ADDRESS'): 0.95, (6, 10, 'PHONE'): 0.8,
                 (11, 15, 'NAME'): 0.1}
        original_rules = rules.copy()
        original_extra = extra.copy()

        select(rules, extra, 0.5)

        self.assertSetEqual(rules, original_rules)
        self.assertDictEqual(extra, original_extra)

    def test_threshold_one_rejects_model_candidate(self):
        rule = (0, 4, 'NAME')
        candidate = (6, 10, 'PHONE')
        self.assertSetEqual(select({rule}, {candidate: 0.99}, 1.0), {rule})


if __name__ == '__main__':
    unittest.main()
