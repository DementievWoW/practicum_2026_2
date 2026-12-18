"""Screen on open controls. No model selection, training or release changes."""
import argparse
from pathlib import Path
import math
import subprocess
from tempfile import TemporaryDirectory

from cpu90_external_overlap import digest, rows
from cpu90_sol_audit import PANEL, load, save

DATA = PANEL.parent / "cpu90-22"
PANELS = ("rewrite", "reviewed", "unseen", "cross")
STRESS = ("rewrite", "reviewed")
EPS = 1e-12


def compare(reference, candidate):
    changes, regressions, gains = {}, [], []
    for name in PANELS:
        base, new = reference[name], candidate[name]
        for record in (base, new):
            q = [record[k]["Q_active"] for k in ("text", "image")]
            if (not all(0 <= v <= 1 for v in q)
                    or not math.isclose(record["score"], .7*q[0]+.3*q[1], abs_tol=EPS, rel_tol=0)):
                raise ValueError(f"{name} invalid score")
        delta = new["score"] - base["score"]
        if delta < -EPS:
            regressions.append(f"{name}.score")
        if name in STRESS and delta > EPS:
            gains.append(name)
        changes[name] = dict(delta_pp=100*delta, score=new["score"])
        for axis in ("text", "image"):
            ref, alt = base[axis], new[axis]
            if (ref["negative_pages"] != alt["negative_pages"]
                    or ref["micro"]["gold"] != alt["micro"]["gold"]
                    or not 0 <= alt["empty_fp"] <= ref["negative_pages"]):
                raise ValueError(f"{name} inconsistent {axis} control")
            alarms = alt["empty_fp"] - ref["empty_fp"]
            if alarms > 0:
                regressions.append(f"{name}.{axis}.empty_fp")
            changes[name][axis] = dict(delta_pp=100*(alt["Q_active"]-ref["Q_active"]),
                                       delta_empty_fp=alarms)
    return dict(panels=changes, regressions=regressions, stress_gains=gains,
                passes_local_screen=bool(gains) and not regressions)


def evaluate_image(image, reference):
    import cpu90_multiformat as bench
    from cpu90_fusion_cache import KNOWN
    import cpu90_reserve_eval as evaluation

    docker = ["docker", "--context", "default"]
    image_id = subprocess.check_output(
        [*docker, "image", "inspect", "--format", "{{.Id}}", image], text=True).strip()
    measured = {}
    for name in PANELS:
        source = KNOWN.get(name, DATA / f"{name}.jsonl")
        frozen = reference[name]["frozen"]["input"]
        if frozen["source_sha256"] != digest(source):
            raise ValueError(f"{name} source changed")
        with TemporaryDirectory() as work:
            folder = Path(work)
            gold, pages, sizes, _, inputs = bench.prepare(folder, list(rows(source)))
            if frozen["inputs"] != inputs:
                raise ValueError(f"{name} rendered inputs changed")
            score, _ = evaluation.run(folder, docker, image_id, name, gold, pages, sizes)
            score["score"] = score.pop("local_mix")
            measured[name] = score
    return image_id, measured


def screen(image=None):
    results = DATA / "results.json"
    components = DATA / "components.json"
    entries = load(results)["results"]
    more = load(components)
    if more["results_sha256"] != digest(results):
        raise ValueError("Mismatched reference and ablation results")
    baseline = {k: entries[k]["arms"]["release"] for k in PANELS}
    report = dict(reference=digest(results), components=digest(components),
                  script=digest(Path(__file__)), independent_validation=False, candidates={})
    if image is not None:
        key, measurements = evaluate_image(image, entries)
        report["candidates"][key] = compare(baseline, measurements)
        report["measurements"] = measurements
    else:
        for panels in ({k: entries[k]["arms"] for k in PANELS}, more["panels"]):
            if any(set(panels[k]) != set(panels[PANELS[0]]) for k in PANELS):
                raise ValueError("Incomplete panel coverage")
            for key in panels[PANELS[0]]:
                result = compare(baseline, {k: panels[k][key] for k in PANELS})
                if key in report["candidates"] and result != report["candidates"][key]:
                    raise ValueError(f"Inconsistent arm {key}")
                report["candidates"][key] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--image", help="Local Docker tag or ID to compare against 11b")
    args = parser.parse_args()
    save(args.out, screen(args.image))
