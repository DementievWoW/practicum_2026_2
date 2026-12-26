"""Seed and capacity sensitivity of an isolated page-context policy."""

import argparse
import json
from pathlib import Path
import random
import statistics

import cpu_memory_pages_synth as experiment


def sweep(seeds=range(3000, 3030), capacities=(16, 32, 64, 128, 256)):
    seeds = tuple(seeds)
    capacities = tuple(capacities)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or not capacities or any(c < 1 for c in capacities):
        raise ValueError('Need multiple seeds and positive capacities')
    result = []
    for capacity in capacities:
        rows = [experiment.run_experiment(seed, capacity) for seed in seeds]
        gains = [r['memory']['correct'] - r['local_control']['correct'] for r in rows]
        state = [r['memory'] for r in rows]
        # Paired bootstrap across independent generated event streams.
        rng = random.Random(4200 + capacity)
        draws = sorted(statistics.mean(gains[rng.randrange(len(gains))] for _ in gains) for _ in range(5000))
        result.append(dict(capacity=capacity, streams=len(rows), pages_per_stream=500,
                           local_correct_mean=statistics.mean(r['local_control']['correct'] for r in rows),
                           memory_correct_mean=statistics.mean(r['memory']['correct'] for r in rows),
                           improvement_mean=statistics.mean(gains), improvement_sd=statistics.stdev(gains),
                           seed_wins=sum(x > 0 for x in gains), seed_ties=sum(x == 0 for x in gains),
                           seed_losses=sum(x < 0 for x in gains),
                           paired_stream_ci95=[draws[124], draws[4874]],
                           ambiguous_matches_mean=statistics.mean(r['ambiguous_matches'] for r in state),
                           degradations_mean=statistics.mean(r['degradations_vs_local'] for r in rows),
                           improvements_mean=statistics.mean(r['improvements_vs_local'] for r in rows),
                           evictions_mean=statistics.mean(r['evictions'] for r in state),
                           confidence='synthetic paired streams; no OCR or official documents'))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new report path')
    rows = sweep()
    with args.out.open('x') as out:
        json.dump(rows, out, indent=2, allow_nan=False)
        out.write('\n')
