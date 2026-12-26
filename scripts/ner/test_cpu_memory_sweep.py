import pytest

from cpu_memory_sweep import sweep


def test_sweep_is_seeded_and_capacity_bounded():
    a = sweep(range(1907, 1909), (1, 64))
    b = sweep(range(1907, 1909), (1, 64))
    assert a == b
    assert [r['capacity'] for r in a] == [1, 64]
    assert all(r['seed_wins'] + r['seed_ties'] + r['seed_losses'] == 2 for r in a)


def test_requires_multiple_streams():
    with pytest.raises(ValueError):
        sweep([1907], (64,))
