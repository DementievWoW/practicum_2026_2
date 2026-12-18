"""Cross-check saved paired results, packaging and CPU rehearsal comparisons."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import cpu90_package
from cpu90_rehearsal import OUT, ROOT, MODES, digest, SEEDS

VERSION = "sha256:6a55ddbf408dfe314e5b0b7a9fa215aad77b4ceff399058bac767fbdbffd5922"
RELEASE = ROOT/"release/cpu90-11b"


def read(name):
    return json.loads((OUT/(name+".json")).read_text())


def scores(v):
    assert abs(.7*v["text"]["Q_active"]+.3*v["image"]["Q_active"]-v["local_mix"]) < 1e-12
    return [v["text"]["Q_active"],v["image"]["Q_active"],v["local_mix"]]


def package():
    checksums = {}
    for line in (RELEASE/"SHA256SUMS").read_text().splitlines():
        sha,name = line.split()
        assert sha == digest(RELEASE/name)
        checksums[name] = sha
    assert set(checksums)=={"practicum-cpu.tar.gz","submission.zip"}
    with ZipFile(RELEASE/"submission.zip") as z:
        names = list(cpu90_package.files())
        assert z.namelist() == names
        for name in names:
            current = (ROOT / name).read_bytes()
            if name == "README.md":
                # 11b predates the appended team and experiment sections.
                current = current.partition("\n## Команда\n".encode())[0]
                assert hashlib.sha256(current).hexdigest() == "c9820ffbdfc2f6b3425e0e9f15a7ca8a4e6d9ca3f8b764b23c98989e58620c70"
            assert z.read(name) == current, name
    return dict(sha256=checksums, files=len(names), image=VERSION)


def replay():
    raw, corrected = read("hold-10-11"), read("reviewed-10-11")
    assert raw["inputs"] == corrected["inputs"]
    for arm in raw["arms"]:
        assert raw["arms"][arm]["sha256"] == corrected["arms"][arm]["sha256"]
    report = {}
    for name in ("reviewed","unseen","cross"):
        current = read(name+"-11b")
        if name == "cross":
            previous = read("cross-11")
            old = read("../cpu90-16/cross-10")["score"]
            reference = previous["score"]
        else:
            previous = read(name+"-10-11")
            old,reference = [previous["arms"][k] for k in ("baseline","candidate")]
        assert current["dataset_sha256"] == previous["dataset_sha256"]
        assert current["inputs"] == previous["inputs"]
        result = current["score"]
        assert result["image_id"] == VERSION
        same = {k:v == result["sha256"][k] for k,v in reference["sha256"].items()}
        report[name] = dict(v10=scores(old),v11=scores(reference),v11b=scores(result),
                            identical_to_11=same, negative_texts=[v["text"]["empty_fp"] for v in (old,result)])
    return report


def stages():
    details = read("stages-11b")
    for module,sha in details["sha"].items():
        assert digest(Path(__file__).with_name(module+".py")) == sha
    result = {}
    for name,run in details["results"].items():
        streams = run["scores"]
        stats = Counter()
        for stage in details["order"]:
            stats.update(streams[stage]["vs_previous"])
        result[name] = dict(rows=run["count"], v10=streams["v10"]["Q_active"],
                            v11b=streams[details["order"][-1]]["Q_active"], changes=stats)
    return dict(total=sum(r["rows"] for r in result.values()), by_source=result)


def learning():
    table = {}
    for file in ("eval","eval-reviewed-11b"):
        data = read(file)
        for split in data["base"]:
            if split == "reviewed":
                assert abs(data["base"][split]["full"]["Q_active"] - read("reviewed-11b")["score"]["text"]["Q_active"]) < 1e-12
            res = {"base":data["base"][split]["full"]["Q_active"]}
            for mode in MODES:
                qs = [data[f"{mode}-{seed}"][split]["full"]["Q_active"] for seed in SEEDS]
                res[mode] = dict(mean=mean(qs), low=min(qs), high=max(qs))
            table[split] = res
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = dict(release=package(),paired=replay(),stages=stages(),learning=learning())
    with args.out.open("x") as f:
        print(json.dumps(data,ensure_ascii=False,indent=2),file=f)
