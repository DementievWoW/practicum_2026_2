"""Offline synthetic bounded-memory experiment; not OCR or corpus evaluation."""

import argparse
import hashlib
import json
import random
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


CAPACITY = 64
WORKERS = 6


def synthetic_stream(count=500, seed=1907):
    if count != 500:
        raise ValueError('Protocol fixes the stream at exactly 500 synthetic pages')
    rng = random.Random(seed)
    owners, documents, sections, fields = range(5), range(3), range(4), range(3)
    canonicals = {}
    pages, gold, repeated = [], [], 0
    seen = set()
    for index in range(count):
        owner, document, section, field = (
            f'o{rng.choice(owners)}', f'd{rng.choice(documents)}',
            f's{rng.choice(sections)}', f'f{rng.choice(fields)}'
        )
        scope = owner, document, section, field
        canonical = canonicals.setdefault(scope, f'v{rng.randrange(12)}')
        target = canonical if rng.random() < .72 else f'v{rng.randrange(12)}'
        if target == canonical and scope in seen:
            repeated += 1
        seen.add(scope)
        distractor = f'v{rng.randrange(12)}'
        while distractor == target:
            distractor = f'v{rng.randrange(12)}'
        candidates = [target, distractor]
        rng.shuffle(candidates)
        observation = rng.random()
        if observation < .67:
            witnesses = (target,)
        elif observation < .77:
            witnesses = (distractor,)
        elif observation < .89:
            witnesses = tuple(candidates)
        else:
            witnesses = ()
        pages.append({'owner': owner, 'document': document, 'section': section,
                      'field': field, 'candidates': tuple(candidates), 'witnesses': witnesses})
        gold.append(target)
    order = list(range(count))
    rng.shuffle(order)
    return [pages[i] for i in order], [gold[i] for i in order], repeated


def digest_candidate(value, salt):
    return hashlib.blake2b(value.encode('utf-8'), key=salt, digest_size=16).digest()


class BoundedContext:
    """LRU stores opaque candidate fingerprints, never raw values or labels."""

    def __init__(self, capacity=CAPACITY):
        if capacity < 1:
            raise ValueError('capacity must be positive')
        self.capacity = capacity
        self.entries = OrderedDict()
        self.evictions = 0

    def confirmed_for(self, scope):
        return {digest for (entry_scope, digest) in self.entries if entry_scope == scope}

    def add(self, scope, digest):
        key = (scope, digest)
        self.entries[key] = None
        self.entries.move_to_end(key)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
            self.evictions += 1


def resolve(pages, *, enabled, seed=1907, capacity=CAPACITY):
    salt = hashlib.sha256(f'synthetic-memory-{seed}'.encode()).digest()
    def prepare(page):
        scope = (page['owner'], page['document'], page['section'], page['field'])
        return (scope, tuple(digest_candidate(x, salt) for x in page['candidates']),
                tuple(digest_candidate(x, salt) for x in page['witnesses']))

    with ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix='memory-digest') as pool:
        prepared = list(pool.map(prepare, pages))
    memory = BoundedContext(capacity)
    predictions = []
    reads = writes = ambiguous = 0
    for page, (scope, candidate_hashes, witness_hashes) in zip(pages, prepared, strict=True):
        selected = 0
        if enabled:
            previous = memory.confirmed_for(scope)
            hits = [i for i, digest in enumerate(candidate_hashes) if digest in previous]
            if previous:
                reads += 1
            if len(hits) == 1:
                selected = hits[0]
            elif len(hits) > 1:
                ambiguous += 1
        predictions.append(page['candidates'][selected])
        if enabled:
            unique_witnesses = set(witness_hashes)
            if len(unique_witnesses) == 1 and next(iter(unique_witnesses)) in candidate_hashes:
                memory.add(scope, next(iter(unique_witnesses)))
                writes += 1
    return predictions, {'reads': reads, 'writes': writes, 'ambiguous_matches': ambiguous,
                         'evictions': memory.evictions, 'resident_entries': len(memory.entries),
                         'capacity': memory.capacity}


def run_experiment(seed=1907, capacity=CAPACITY):
    pages, gold, repeated_pages = synthetic_stream(500, seed)
    local, _ = resolve(pages, enabled=False, seed=seed, capacity=capacity)
    remembered, stats = resolve(pages, enabled=True, seed=seed, capacity=capacity)
    correct_local = [pred == target for pred, target in zip(local, gold, strict=True)]
    correct_memory = [pred == target for pred, target in zip(remembered, gold, strict=True)]
    improvements = sum(not before and after for before, after in zip(correct_local, correct_memory, strict=True))
    degradations = sum(before and not after for before, after in zip(correct_local, correct_memory, strict=True))
    switches = sum((a['owner'], a['section']) != (b['owner'], b['section'])
                   for a, b in zip(pages, pages[1:]))
    return {'scope': '500 synthetic shuffled local events; not OCR; no external text/data',
            'pages': 500, 'seed': seed, 'cpu_workers': WORKERS, 'capacity': capacity,
            'owner_section_switches': switches, 'repeated_scope_events': repeated_pages,
            'local_control': {'correct': sum(correct_local), 'incorrect': 500 - sum(correct_local)},
            'memory': {'correct': sum(correct_memory), 'incorrect': 500 - sum(correct_memory), **stats},
            'improvements_vs_local': improvements, 'degradations_vs_local': degradations,
            'prediction_changes': sum(a != b for a, b in zip(local, remembered, strict=True)),
            'raw_values_or_gold_stored': False,
            'claim': 'synthetic context selection and isolation only; not OCR evidence'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1907)
    parser.add_argument('--capacity', type=int, default=CAPACITY)
    args = parser.parse_args(argv)
    if args.report.exists():
        parser.error('Report path must be unused')
    result = run_experiment(args.seed, args.capacity)
    with args.report.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
