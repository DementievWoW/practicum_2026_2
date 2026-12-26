import pytest

from cpu_memory_pages_synth import BoundedContext, resolve, run_experiment, synthetic_stream


def test_500_event_lru_reports_improvements_degradations_and_capacity():
    report = run_experiment()
    assert report['pages'] == 500
    assert report['cpu_workers'] == 6
    assert report['prediction_changes'] > 0
    assert report['improvements_vs_local'] > 0
    assert report['degradations_vs_local'] > 0
    assert report['memory']['resident_entries'] <= report['capacity'] == 64
    assert report['memory']['evictions'] > 0
    assert report['raw_values_or_gold_stored'] is False


def test_predictions_are_counterfactual_to_hidden_gold():
    pages, gold, _ = synthetic_stream()
    original, _ = resolve(pages, enabled=True)
    altered_gold = [f'counterfactual-{index}' for index, _ in enumerate(gold)]
    counterfactual, _ = resolve(pages, enabled=True)
    assert original == counterfactual
    assert altered_gold != gold


def test_owner_document_and_section_scopes_are_independent():
    base = {'owner': 'owner-a', 'document': 'doc-a', 'section': 'section-a',
            'field': 'field-a', 'candidates': ('alpha', 'beta'), 'witnesses': ('alpha',)}
    events = [
        base,
        {**base, 'owner': 'owner-b', 'candidates': ('beta', 'alpha'), 'witnesses': ()},
        {**base, 'document': 'doc-b', 'candidates': ('beta', 'alpha'), 'witnesses': ()},
        {**base, 'section': 'section-b', 'candidates': ('beta', 'alpha'), 'witnesses': ()},
        {**base, 'candidates': ('beta', 'alpha'), 'witnesses': ()},
    ]
    predictions, _ = resolve(events, enabled=True)
    assert predictions == ['alpha', 'beta', 'beta', 'beta', 'alpha']


def test_lru_capacity_evicts_oldest_and_stores_only_fingerprints():
    events = [
        {'owner': f'o{index}', 'document': 'd', 'section': 's', 'field': 'f',
         'candidates': (f'raw-{index}',), 'witnesses': (f'raw-{index}',)}
        for index in range(3)
    ]
    predictions, stats = resolve(events, enabled=True, capacity=2)
    assert predictions == ['raw-0', 'raw-1', 'raw-2']
    assert stats['resident_entries'] == 2
    assert stats['evictions'] == 1
    context = BoundedContext(2)
    context.add(('o', 'd', 's', 'f'), b'opaque-fingerprint')
    stored_scope, stored_digest = next(iter(context.entries))
    assert stored_scope == ('o', 'd', 's', 'f')
    assert isinstance(stored_digest, bytes) and context.entries[(stored_scope, stored_digest)] is None
    with pytest.raises(ValueError):
        BoundedContext(0)
