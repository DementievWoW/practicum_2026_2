"""Run frozen CPU images on external text only. Keep raw inputs and outputs in a private scratch directory."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(paths, work, versions):
    work.mkdir(parents=True, exist_ok=False)
    src = work / "input"
    (src / "images").mkdir(parents=True)
    data = src / "text_input.jsonl"
    counts = []
    with data.open("x", encoding="utf-8") as out:
        n = 0
        for path in paths:
            start = n
            with path.open(encoding="utf-8") as f:
                for r in map(json.loads, f):
                    text = r["text"]
                    if not text.strip() or len(text) > 25000:
                        raise ValueError("Text outside contract")
                    n += 1
                    print(json.dumps({"id": str(n), "text": text}, ensure_ascii=False), file=out)
            counts.append({"rows": n-start, "sha256": sha(path)})
    d = ["docker", "--context", "default"]
    images = [subprocess.check_output([*d, "image", "inspect", "--format", "{{.Id}}", v],
                                      text=True).strip() for v in versions]
    if len(set(images)) != 2:
        raise ValueError("Expected distinct images")
    print("Frozen", n, counts, images, flush=True)
    results = {"datasets": counts, "inputs_sha256": sha(data), "arms": {}}
    for key, image in zip(("baseline", "candidate"), images, strict=True):
        dst = work / key
        dst.mkdir()
        t = perf_counter()
        subprocess.run([*d, "run", "--rm", "--network", "none", "-v", f"{src}:/data/input:ro",
                        "-v", f"{dst}:/data/output", image, "python", "predict.py",
                        "--input", "/data/input", "--output", "/data/output"], check=True)
        seconds = perf_counter()-t
        if (dst/"img_pred.jsonl").stat().st_size:
            raise ValueError("Unexpected pages")
        results["arms"][key] = {"image": image, "seconds": seconds, "sha256": sha(dst/"text_pred.jsonl")}
        print(key, results["arms"][key], flush=True)
    with (work/"manifest.json").open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--baseline", default="practicum-cpu:cpu90-09")
    parser.add_argument("--candidate", default="practicum-cpu:cpu90-10")
    args = parser.parse_args()
    run(args.datasets, args.work.resolve(), [args.baseline, args.candidate])
