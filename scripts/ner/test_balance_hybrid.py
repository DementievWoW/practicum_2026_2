from balance_eval import n, s
from balance_hybrid import decode, select_budget, select_legacy, sweep


def test_additive_filters_before_wis_and_keeps_adjacent_spans():
    rules = {(2, 5, "A")}
    scores = {(3, 8, "B"): .99, (5, 7, "B"): .8, (6, 9, "C"): .7,
              (0, 2, "C"): .3}
    assert decode("additive", rules, scores, .2) == rules | {(5, 7, "B"), (0, 2, "C")}


def test_replacement_drops_only_conflicts_with_wis_winners():
    rules = {(0, 2, "A"), (3, 6, "A"), (8, 10, "A")}
    scores = {(3, 5, "B"): .9, (4, 9, "C"): .7, (10, 11, "B"): .5}
    assert decode("replacement", rules, scores, .2) == {
        (0, 2, "A"), (3, 5, "B"), (8, 10, "A"), (10, 11, "B")}
    assert decode("replacement", rules, scores, 1.) == rules


def test_agreement_requires_exact_typed_support_and_strict_threshold():
    rules = {(0, 2, "A"), (3, 5, "A"), (6, 8, "A"), (9, 10, "A")}
    scores = {(0, 2, "A"): .9, (3, 5, "B"): .99, (6, 9, "A"): .9,
              (9, 10, "A"): .5, (11, 12, "A"): .99}
    assert decode("agreement", rules, scores, .5) == {(0, 2, "A")}


def test_calibration_budget_and_historical_policy():
    a = n.LABELS[0]
    rows = [{"entities": [{"start": 0, "end": 1, "type": a}]}, {"entities": []}]
    scores = [{(0, 1, a): .6}, {(0, 1, a): .4}]
    grid = sweep(rows, [set(), set()], scores, "B7")
    assert select_budget(grid, 0)["threshold"] == .5
    assert select_budget(grid, 1)["FP"] == 0
    from balance_eval import calibrate

    assert select_legacy(grid)["threshold"] == calibrate(rows, scores, n.LABELS)
    assert [point["threshold"] for point in grid] == list(s.GRID)
