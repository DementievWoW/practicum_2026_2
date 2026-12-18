"""Benchmark warm text prediction and forked workers, including serialization."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import statistics
from time import perf_counter

import torch

import cpu90_audit as audit
import cpu90_runtime as runtime
import cpu90_speed as speed
import cpu90_text as texts
import scraber80


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime._detector = runtime.Detector()
    rows = texts.rows_for("c200-dev")
    fn = runtime._detector.spans
    for row in rows[:8]:
        fn(row["text"])
    runs = [speed.measure(rows, fn) for _ in range(3)]
    p95 = statistics.median(r["p95_ms"] for r in runs)
    print("C200 dev p95", p95, flush=True)
    records = [("text", {"id": row["id"], "text": row["text"]}) for row in rows]
    cpus = runtime.available_cpus()
    counts = sorted({cpus} | {1 << n for n in range(cpus.bit_length())})
    result = {}
    hashes = set()
    for workers in counts:
        times = []
        for _ in range(3):
            start = perf_counter()
            answers = list(runtime.parallel(iter(records), workers))
            times.append(perf_counter()-start)
            hashes.add(hashlib.sha256(json.dumps(answers).encode()).hexdigest())
        if len(hashes) != 1 or len(answers) != len(records):
            raise ValueError("Non-deterministic or incomplete predictions")
        result[workers] = {"seconds": times, "median_docs_s": len(records)/statistics.median(times)}
        print(workers, result[workers], flush=True)
    audit.save(args.out, {"rows": len(rows), "split": "c200-dev", "threads_per_process": 1,
                          "single_warm": runs, "p95_ms": p95,
                          "pool_including_fork": result, "jsonl_digest": next(iter(hashes)),
                          "source_sha": scraber80.file_hash(Path(runtime.__file__)),
                          "parent_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
