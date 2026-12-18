"""Run ECON-03..10 and ECON-12 sequentially; --final never trains or reselects."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import econ03

STEPS = (*range(3, 11), 12)
INFERENCE_FIELDS = {
    3: ("sources", "seed", "calibrators", "score_grid", "family_split_per_domain"),
    4: ("model", "threshold", "official51"),
    5: ("model", "threshold"), 6: ("model", "threshold"), 7: ("model", "threshold"),
    8: ("scorer", "reward_model", "penalty", "official51"),
    9: ("decoder", "router", "policy"), 10: ("decoder", "selection"),
    12: ("decoder", "absolute_tolerance", "relative_tolerance"),
}
FINGERPRINT_VERSION = 1


def inference_fingerprint(number, report):
    """Versioned frozen inference identity, independent of dev/final/report hashes."""
    content = {"fingerprint_version": FINGERPRINT_VERSION, "experiment": number,
               "cache_sha256": report["cache_sha256"],
               "inference": {field: report[field] for field in INFERENCE_FIELDS[number]}}
    if number in (5, 6, 7):
        content["text_sha256"] = report["text_sha256"]
    raw = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_final_reports(reports, cache_sha):
    """Validate stable embedded dependencies, not evaluation-mutated file hashes."""
    fingerprints = {}
    for number in STEPS:
        report = reports[number]
        if report["cache_sha256"] != cache_sha:
            raise ValueError(f"ECON-{number:02d} frozen cache mismatch")
        fingerprints[number] = inference_fingerprint(number, report)
    if reports[8]["scorer"] != reports[4]["model"] or reports[8]["official51"] != reports[4]["official51"]:
        raise ValueError("ECON-08 embeds a different frozen ECON-04 model/inventory")
    decoder = {field: reports[8][field] for field in ("scorer", "reward_model", "penalty", "official51")}
    for number in (9, 10, 12):
        if reports[number]["decoder"] != decoder:
            raise ValueError(f"ECON-{number:02d} embeds a different ECON-08 decoder")
    if len({reports[number]["text_sha256"] for number in (5, 6, 7)}) != 1:
        raise ValueError("ECON-05/06/07 were frozen on different C4 text versions")
    return fingerprints


def read_reports():
    return {number: json.loads((econ03.OUT / f"{number:02d}.json").read_text(encoding="utf-8"))
            for number in STEPS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Require all frozen dev reports; sequential final evaluation only")
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    before = None
    if args.final:
        reports = read_reports()  # Fail before any final access if a prerequisite is missing.
        cache_sha = econ03.file_sha256(econ03.CACHE)
        before = validate_final_reports(reports, cache_sha)
        text_path = econ03.BASE / "hard-c4" / "pairs.jsonl"
        if econ03.file_sha256(text_path) != reports[5]["text_sha256"]:
            raise ValueError("Frozen C4 text version has changed")
    for number in STEPS:
        command = [sys.executable, str(scripts / f"econ{number:02d}.py")]
        if args.final:
            command.append("--final")
        print(f"ECON-{number:02d}: {'final' if args.final else 'dev'}", flush=True)
        subprocess.run(command, cwd=scripts.parents[1], check=True)
        if args.final:
            report = json.loads((econ03.OUT / f"{number:02d}.json").read_text(encoding="utf-8"))
            if inference_fingerprint(number, report) != before[number]:
                raise RuntimeError(f"ECON-{number:02d} changed its frozen inference artifact")
            if report.get("final", {}).get("status", "").startswith("withheld") or "final" not in report:
                raise RuntimeError(f"ECON-{number:02d} did not publish final results")
    reports = read_reports()
    cache_sha = econ03.file_sha256(econ03.CACHE)
    after = validate_final_reports(reports, cache_sha)
    if args.final and (before != after or cache_sha != reports[3]["cache_sha256"]):
        raise RuntimeError("Frozen inference/cache versions changed during final evaluation")
    manifest = {"fingerprint_version": FINGERPRINT_VERSION, "mode": "final" if args.final else "dev",
                "steps": STEPS, "cache_sha256": cache_sha,
                "inference_sha256": {f"{number:02d}": value for number, value in after.items()},
                "versioning": "Full report hashes are historical provenance only; final metrics mutate reports, not embedded inference artifacts."}
    path = econ03.OUT / ("run-final.json" if args.final else "run-dev.json")
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(path)


if __name__ == "__main__":
    main()
