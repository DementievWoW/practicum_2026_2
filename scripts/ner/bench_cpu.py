"""Offline CPU throughput and per-batch service latency for the TCN."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import statistics
import threading
import time

import psutil
import torch

from predict_cpu import infer, initialize


def measure(pool, batches):
    stop = threading.Event()
    process = psutil.Process()
    peak = 0

    def sample_memory():
        nonlocal peak
        while not stop.is_set():
            total = 0
            for item in [process, *process.children(recursive=True)]:
                try:
                    total += item.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, total)
            stop.wait(0.02)

    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    try:
        start = time.perf_counter()
        results = list(pool.map(infer, batches, chunksize=1)) if pool else list(map(infer, batches))
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        monitor.join()
    latency = sorted(seconds * 1000 for seconds, _ in results)
    predictions = sorted(prediction for _, batch in results for prediction in batch)
    return {
        "docs_per_second": len(predictions) / elapsed,
        "median_batch_ms": statistics.median(latency),
        "p95_batch_ms": latency[math.ceil(0.95 * len(latency)) - 1],
        "peak_process_tree_rss_mib": peak / 2**20,
        "prediction_sha256": hashlib.sha256(json.dumps(predictions).encode()).hexdigest(),
        "documents": len(predictions),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--documents", type=int, default=512)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True, help="Total intra-op budget")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch, args.workers, args.threads, args.documents, args.repeats) < 1 or args.threads % args.workers:
        parser.error("positive sizes required; threads must be divisible by workers")

    rows = sorted(
        ((row["id"], row["text"]) for row in map(json.loads, args.input.read_text().splitlines()[:args.documents])),
        key=lambda row: len(row[1]),
    )
    if not rows:
        parser.error("input has no documents")
    batches = [rows[i:i + args.batch] for i in range(0, len(rows), args.batch)]
    init = (args.checkpoint, args.width, args.threads // args.workers, batches[len(batches) // 2])
    if args.workers == 1:
        initialize(*init)
        measurements = [measure(None, batches) for _ in range(args.repeats)]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize, initargs=init,
        ) as pool:
            list(pool.map(infer, [init[-1]] * (2 * args.workers)))
            measurements = [measure(pool, batches) for _ in range(args.repeats)]

    if len({row["prediction_sha256"] for row in measurements}) != 1:
        raise RuntimeError("predictions changed between repeats")
    print(json.dumps({
        **vars(args), "torch": str(torch.__version__), "system": platform.platform(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)), "precision": "fp32",
        "measurements": measurements,
    }, default=str))


if __name__ == "__main__":
    main()
