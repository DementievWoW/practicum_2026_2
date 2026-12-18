"""Measure serial stages on a small input. No predictions or input content in the report."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch


def profile(root):
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    stages = Counter()
    start = perf_counter()
    import cpu90_runtime as runtime
    runtime.torch.set_num_threads(1)
    runtime.torch.set_num_interop_threads(1)
    stages["imports"] = perf_counter()-start

    def timed(key, fn, *args, **kwargs):
        now = perf_counter()
        ans = fn(*args, **kwargs)
        stages[key] += perf_counter()-now
        return ans

    detector = timed("models", runtime.Detector)
    command = subprocess.run
    def track(args, **kw):
        return timed(Path(args[0]).name, command, args, **kw)

    counts = Counter()
    spans = detector.spans
    def detect(text, **kwargs):
        return timed("spans", spans, text, **kwargs)

    detector.spans = detect
    with TemporaryDirectory() as work, patch.object(subprocess, "run", track):
        out = Path(work)
        with (out/"text").open("w") as texts, (out/"pages").open("w") as pages:
            handles = {"text": texts, "img": pages}
            for kind, *args in runtime.tasks(root):
                counts[kind] += 1
                row = detector.text(*args) if kind == "text" else detector.image(*args)
                now = perf_counter()
                handles[kind].write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                stages["encode_write"] += perf_counter()-now
    elapsed = perf_counter()-start
    stages["read_geometry_and_other"] = elapsed-sum(stages.values())
    return {"counts": counts, "seconds": stages, "total": elapsed, "workers": 1,
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as handle:
        json.dump(profile(args.input), handle, indent=2, allow_nan=False)
