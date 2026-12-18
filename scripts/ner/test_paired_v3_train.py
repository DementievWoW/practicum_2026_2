"""Training-only contracts; fixtures are authored here, not evaluation documents."""

from unittest.mock import patch

import pytest
import torch

import paired_v3_train as p


LABELS = ["ИМЯ", "ГОРОД"]


def fixture():
    text = "Имя: Иван; город: Москва."
    return {"id": "authored:one", "text": text, "entities": [
        {"start": text.index("Иван"), "end": text.index("Иван") + 4, "type": "ИМЯ"}]}


def test_text_gold_id_parity_all_arms():
    row = fixture()
    r = p.item(row, LABELS)
    assert r["id"] == row["id"]
    assert r["text_sha256"] == p.digest(row["text"].encode())
    assert r["gold_sha256"] == p.digest(p.packed(row["entities"]))
    for views in p.ARMS.values():
        (ids, chars, hints, available), y = p.batch([r], views, "cpu")
        assert torch.equal(ids[0], ids[1]) and torch.equal(chars[0], chars[1])
        assert torch.equal(y[0], y[1]) and torch.equal(hints[0], hints[1])
        assert available.tolist() == list(views)
    raw = p.item(row, LABELS, rules=False)
    assert raw["offsets"] == r["offsets"]
    assert torch.equal(raw["ids"], r["ids"]) and torch.equal(raw["y"], r["y"])


def test_source_mask_ablation():
    row = fixture()
    offsets = p.encode(row["text"], 6)[0]
    def candidate(kind):
        return pii_candidate(5, 9, kind)
    def pii_candidate(a, b, kind):
        return p.pii_rules.Candidate(a, b, kind, "authored")
    with patch.object(p.pii_rules, "scan", return_value=[candidate("ИМЯ")]), \
         patch.object(p.v3_fields, "proposals", return_value=[candidate("ГОРОД")]), \
         patch.object(p.v3_lexicon, "proposals", return_value=[candidate("ИМЯ")]):
        full = p.evidence(row["text"], offsets, LABELS)
        width = 3 * len(LABELS)
        for i, source in enumerate(p.SOURCES):
            masked = p.evidence(row["text"], offsets, LABELS,
                                sources=tuple(s for s in p.SOURCES if s != source))
            assert full[:, i * width:(i + 1) * width].any()
            assert not masked[:, i * width:(i + 1) * width].any()
            expected = full.clone()
            expected[:, i * width:(i + 1) * width] = 0
            assert torch.equal(masked, expected)
        assert not p.evidence(row["text"], offsets, LABELS, sources=()).any()


def test_available_absent_vs_empty_and_no_leakage():
    torch.manual_seed(7)
    model = p.LexTCN(LABELS).eval()
    with torch.no_grad():
        model.rule_projection.weight.fill_(0.1)
    r = p.item(fixture(), LABELS)
    ids, chars = r["ids"][None], r["chars"][None]
    empty = torch.zeros(1, len(r["y"]), 3 * 3 * len(LABELS))
    absent = model(ids, chars, empty, torch.tensor([0.]))
    poisoned = model(ids, chars, torch.ones_like(empty), torch.tensor([0.]))
    present_empty = model(ids, chars, empty, torch.tensor([1.]))
    assert torch.equal(absent, poisoned)
    assert not torch.equal(absent, present_empty)


def test_loss_is_mean_ce():
    logits = torch.randn(4, 3, 5, requires_grad=True)
    y = torch.tensor([[0, 1, -100], [2, 3, 4]]).repeat(2, 1)
    expected = sum(p.F.cross_entropy(z.transpose(1, 2), t)
                   for z, t in zip(logits.chunk(2), y.chunk(2))) / 2
    assert torch.equal(p.paired_loss(logits, y), expected)
    expected.backward()
    assert logits.grad[:2].abs().sum() and logits.grad[2:].abs().sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires local CUDA")
def test_cuda_ce_deterministic_forward_backward():
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        logits = torch.randn(4, 3, 5, device="cuda", requires_grad=True)
        y = torch.tensor([[0, 1, -100], [2, 3, 4]], device="cuda").repeat(2, 1)
        p.paired_loss(logits, y).backward()
        assert torch.isfinite(logits.grad).all()
    finally:
        torch.use_deterministic_algorithms(previous)


def test_selection_reproducible_proportional_not_prefix():
    rows = [{"id": str(i), "text": str(i), "source": "a" if i < 80 else "b",
             "language": "ru"} for i in range(100)]
    selected, stats = p.select(rows, 20, 42)
    again, _ = p.select(reversed(rows), 20, 42)
    assert selected == again
    assert [s["selected"] for s in stats] == [16, 4]
    assert len({r["id"] for r in selected}) == 20
    assert selected != rows[:20]
    assert selected != p.select(rows, 20, 43)[0]
    with pytest.raises(ValueError, match="duplicate"):
        p.select(rows + [rows[0]], 20, 42)


def test_checkpoint_load_both_views(tmp_path):
    model = p.LexTCN(LABELS)
    for arm in p.ARMS:
        (tmp_path / arm).mkdir()
        torch.save({"weights": model.state_dict(), "labels": LABELS}, tmp_path / arm / "model.pt")
        predict = p.load(tmp_path, arm)
        for guided in (False, True):
            assert isinstance(predict(fixture()["text"], guided), set)
            assert predict("", guided) == set()
        with patch.object(p.pii_rules, "scan", side_effect=AssertionError("raw invoked rules")):
            predict(fixture()["text"], False)
    with pytest.raises(ValueError):
        p.load(tmp_path, "unknown")
