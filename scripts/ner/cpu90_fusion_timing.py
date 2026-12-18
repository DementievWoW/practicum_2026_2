"""Time a fresh offline Docker process three times on the C200, E7 and Shift replay."""
import argparse
import os
from pathlib import Path
import statistics
import subprocess
from time import perf_counter

from cpu90_external_overlap import digest
from cpu90_fusion_cache import IMAGE
from cpu90_sol_audit import load, save
import cpu90_e2e


def benchmark(root, output):
    if not (root/"gold.json").exists():
        cpu90_e2e.make(root)
    src = root.resolve()/"input"
    result = []
    for i in range(3):
        dst = output.resolve()/f"timed-{i}"
        dst.mkdir()
        load1 = os.getloadavg()[0]
        start = perf_counter()
        subprocess.run(["docker","--context","default","run","--rm","--network","none",
                        "-v",f"{src}:/data/input:ro","-v",f"{dst}:/data/output",
                        IMAGE,"python","predict.py","--input","/data/input","--output","/data/output"],
                       check=True)
        elapsed = perf_counter()-start
        check = dst.parent/f"time-{i}.json"
        cpu90_e2e.score(root,dst,check)
        data = load(check)
        if data["counts"] != {"text":516,"image":434}:
            raise ValueError("Unexpected workload")
        result.append(dict(seconds=elapsed,sha256=data["sha256"],load1_at_start=load1))
        print(i,elapsed,flush=True)
    assert all(r["sha256"] == result[0]["sha256"] for r in result)
    save(output/"docker-timing.json",dict(image=IMAGE,runs=result,counts=data["counts"],
         median=statistics.median(r["seconds"] for r in result),source=digest(Path(__file__)),
         logical_cpus=len(os.sched_getaffinity(0)),input_text_sha256=digest(src/"text_input.jsonl"),
         gold_sha256=digest(root/"gold.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    benchmark(args.work,args.output)
