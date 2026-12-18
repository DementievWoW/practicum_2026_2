"""Check the offline Docker extension against the precomputed CPU experiments."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from cpu90_ensemble_cli import WIDTHS
from cpu90_external_overlap import rows, digest
from cpu90_fusion import combine, project
from cpu90_generalization_gate import DATA
from cpu90_sol_audit import load, save

DOCKER = ["docker", "--context", "default"]


def expected(pred, mode):
    if mode in pred:
        return pred[mode]
    votes = set(map(tuple, pred["micro" + mode[3:]]))
    return sorted(combine(set(map(tuple, pred["release"])), [votes], 1))


def check(pairs, output, mode):
    paths = [output / f"{k}_pred.jsonl" for k in ("text", "img")]
    for (row, answer), t, i in zip(pairs, *(rows(f) for f in paths), strict=True):
        c = row["capture"]
        if not (row["id"] == answer["id"] and c["id"] == t["id"] == i["id"] and i["page"] == 0):
            raise ValueError(f"{mode} wrong document")
        if mode == "release" and (t["entities"] != c["text_ref"] or i["entities"] != c["image_ref"]):
            raise ValueError(f"Different 11b output in {c['id']}")
        spans = [(e["start"], e["end"], e["type"]) for e in t["entities"]]
        boxes = [dict(type=e["type"], bbox=e["bbox"]) for e in i["entities"]]
        if (spans != list(map(tuple, expected(answer["text"], mode)))
                or boxes != project(expected(answer["image"], mode), c)):
            raise ValueError(f"{mode} mismatched predictions in {row['id']}")
    return dict(pairs=len(pairs), outputs={f.name: digest(f) for f in paths})


def verify(root, image):
    ref = load(DATA / "results.json")["results"]["rewrite"]["frozen"]
    source, pred = root / "paired.jsonl", root / "predictions.jsonl"
    if digest(source) != ref["input"]["paired_sha256"] or digest(pred) != ref["predictions"]:
        raise ValueError("Cache does not match the recorded experiment")
    pairs = list(zip(rows(source), rows(pred), strict=True))
    image_id = subprocess.check_output(
        [*DOCKER, "image", "inspect", "--format", "{{.Id}}", image], text=True).strip()
    tests = {}
    with TemporaryDirectory() as work:
        sample = Path(work) / "sample"
        (sample / "images").mkdir(parents=True)
        short = pairs[:16]
        with (sample / "text_input.jsonl").open("x", encoding="utf-8") as file:
            for row, _ in short:
                uid = row["capture"]["id"]
                print(json.dumps(dict(id=uid, text=row["text"]), ensure_ascii=False), file=file)
                source_page, = (root / "input/images").glob(uid + ".*")
                shutil.copyfile(source_page, sample / "images" / source_page.name)
        for mode in ("release", *WIDTHS):
            full = mode in ("release", "micro_union")
            src = root / "input" if full else sample
            dest = Path(work) / mode
            dest.mkdir()
            cmd = [*DOCKER, "run", "--rm", "--network", "none", "-v", f"{src}:/data/input:ro",
                   "-v", f"{dest}:/data/output", image_id]
            if mode != "release":
                cmd.extend(["python", "scripts/ner/cpu90_ensemble_cli.py", "--input", "/data/input",
                            "--output", "/data/output", "--mode", mode])
            subprocess.run(cmd, check=True)
            tests[mode] = check(pairs if full else short, dest, mode)
            print(mode, tests[mode]["pairs"], "OK", flush=True)
    return dict(image=image_id, modes=tests, report=digest(DATA / "results.json"),
                script=digest(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rewrite", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--image", default="practicum-cpu:lab-micro22")
    args = p.parse_args()
    save(args.out, verify(args.rewrite.resolve(), args.image))
