"""CPU microbenchmark on identical short records, including fork, loading and writes to IPC."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import resource
import statistics
from time import perf_counter

import torch

import cpu90_audit as audit
import cpu90_runtime as runtime
import cpu90_text as texts
import scraber80


def initialize():
    runtime._detector = runtime.Detector()


def benchmark(tasks, workers, batch, shared):
    runtime._detector = None
    t = perf_counter()
    if shared:
        initialize()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"),
                             initializer=None if shared else initialize) as pool:
        results = list(pool.map(runtime.infer, tasks, chunksize=batch))
    duration = perf_counter() - t
    if len(results) != len(tasks) or any(
            json.loads(line)["id"] != row["id"] for (_, line), (_, row) in zip(results, tasks)):
        raise ValueError("Incomplete or reordered results")
    return duration, hashlib.sha256(json.dumps(results).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=runtime.available_cpus())
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tasks = [("text", {"id": row["id"], "text": row["text"]}) for row in texts.rows_for("c200-dev")]
    order = [(mode, size) for size in (1, 8, 16, 32) for mode in ("shared", "separate")]
    runs = {f"{m}-{b}": [] for m, b in order}
    digests = set()
    for _ in range(3):
        for mode, batch in order:
            elapsed, digest = benchmark(tasks, args.workers, batch, mode == "shared")
            runs[f"{mode}-{batch}"].append(elapsed)
            digests.add(digest)
            if len(digests) != 1:
                raise ValueError("Batch changed output")
        order = order[3:] + order[:3]
    rates = {k: len(tasks)/statistics.median(v) for k,v in runs.items()}
    print(rates)
    audit.save(args.out, {"workers": args.workers, "rows": len(tasks), "seconds": runs,
                          "median_docs_s": rates, "jsonl_digest": next(iter(digests)),
                          "source_sha": scraber80.file_hash(Path(runtime.__file__)),
                          "max_single_child_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss})


if __name__ == "__main__":
    main()
