"""Build blind Sol packets on three external corpora. Publish offsets, never raw source texts."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess

from cpu90_external_overlap import rows, digest, norm, BASE
from dual_label import decode

SOURCES = {
    "alrosait": ("alrosait/pii-synthetic-ru", "f4ca8b47473e6130fb9ff5b84e41a2844644c9fd",
                 "synthetic_pii.jsonl", "205a6fad30babb1e4a0f58f40cd93139f6ed6929dc7d483a6d51e1b3c3323016"),
    "scanpatch": ("scanpatch/pii-ner-corpus-synthetic-controlled", "6af0587dde068d90d8a1080285159c374b46a09b",
                  "data/train-00000-of-00001.parquet", "8e742bf0d39d4db7f2eb1f6c6b6cf9480536769ab31bcfbc6cd986fd1a3be37e"),
    "scanpatch_test": ("scanpatch/pii-ner-corpus-synthetic-controlled", "6af0587dde068d90d8a1080285159c374b46a09b",
                       "data/test-00000-of-00001.parquet", "5d44f419692282285ae811bd54b69e57bb44121e31f3628408e203f9416371ba"),
    "rmr": ("redmadrobot-rnd/pii_train", "1a74b9f108bf8c4a5f06c00243ad3bc5c01d6aa5",
            "train.csv", "612586403223c0a1d8f23281b8f299e20c53287ceafeca4cb33e15937853f6c6"),
}
P = BASE / "ml_scraber"
SEED = 982770


def read_external(root, key):
    repo, rev, filename, sha = SOURCES[key]
    path = root / (repo.split("/")[0]+"-"+Path(filename).name)
    if not path.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{filename}"
        subprocess.run(["curl", "-fsSL", "--retry", "2", url, "-o", str(path)], check=True)
    if digest(path) != sha:
        raise ValueError(f"{key} source changed")
    if filename.endswith(".csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            return [r["text"] for r in csv.DictReader(stream)]
    if filename.endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.read_table(path, columns=["text"])["text"].to_pylist()
    return [r["text"] for r in rows(path)]


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as out:
        print(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2), file=out)


def prepare(root, previous):
    refs = [previous / k / "input/text_input.jsonl" for k in ("external", "external2")]
    refs.extend([P / k for k in ("c200/train.jsonl", "cpu90-15/cross.jsonl", "cpu90-16/unseen.jsonl",
                                  "cpu90-20/reviewed.jsonl", "cpu90-22/rewrite.jsonl")])
    known = {sha(norm(r["text"])) for path in refs for r in rows(path)}
    saved, selected, report = set(), [], {}
    rng = random.Random(SEED)
    for key in ("scanpatch_test", "alrosait", "scanpatch", "rmr"):
        data = read_external(root, key)
        counts, pool = Counter(), []
        for j, text in enumerate(data):
            counts["total"] += 1
            h = sha(norm(text))
            if not text.strip() or len(text) > 25000:
                counts["invalid"] += 1
            elif h in known:
                counts["seen"] += 1
            elif h in saved:
                counts["duplicate"] += 1
            else:
                saved.add(h)
                counts["distinct_new"] += 1
                if key != "scanpatch_test" and 45 <= len(text) <= 235 and re.search("[А-Яа-яЁё]", text):
                    pool.append((key, j, text))
        report[key] = dict(counts)
        if key != "scanpatch_test":
            selected.extend(rng.sample(pool, 60))
    index, batches = {}, [dict() for _ in range(5)]
    for i, (key, j, text) in enumerate(selected):
        uid = f"doc{i:03d}"
        index[uid] = dict(source=key, row=j, sha256=sha(text))
        for author in (i % 5, (i+1+i//60) % 5):
            batches[author][uid] = text
    for i, batch in enumerate(batches):
        assert len(batch) == 72
        write(root/f"blind{i}.json", batch)
    write(root/"index.json", index)
    write(root/"coverage.json", dict(sources=report, total_distinct_new=len(saved),
          references=[dict(name="/".join(f.parts[-3:]),sha256=digest(f)) for f in refs]))
    print(report, len(saved), flush=True)


def merge(work, out):
    from cpu90_luna_audit import unique_pairs, spans

    def load(name):
        return json.loads((work / name).read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)

    index = load("index.json")
    if len(index) != 180:
        raise ValueError("Missing source IDs")
    votes = {k: [] for k in index}
    for i in range(5):
        packet, answer = load(f"blind{i}.json"), load(f"sol{i}.json")
        if len(answer) != 72 or packet.keys() != answer.keys():
            raise ValueError("Invalid annotation packet")
        for key, text in packet.items():
            if sha(text) != index[key]["sha256"]:
                raise ValueError("Text changed")
            votes[key].append(dict(reader=i, entities=decode(text, answer[key])))
    reports = {key: Counter() for key in ("alrosait", "scanpatch", "rmr")}
    result = {"consensus": [], "disputed": []}
    for key, pair in votes.items():
        a, b = pair
        a, b = spans(a["entities"]), spans(b["entities"])
        stat = reports[index[key]["source"]]
        stat.update(documents=1, consensus=int(a == b), disputed=int(a != b),
                    shared=len(a & b), annotations=len(a)+len(b))
        row = dict(id=key, **index[key])
        if a == b:
            result["consensus"].append(dict(**row, entities=pair[0]["entities"]))
        else:
            result["disputed"].append(dict(**row, votes=pair))
    out.mkdir(exist_ok=True, parents=True)
    for name, records in result.items():
        with (out / f"external-{name}.jsonl").open("x", encoding="utf-8") as f:
            for r in records:
                print(json.dumps(r, ensure_ascii=False), file=f)
    totals = sum(reports.values(), Counter())
    report = dict(sources=reports, total=totals, agreement_f1=2*totals["shared"]/totals["annotations"],
                  pinned_files=SOURCES, coverage=load("coverage.json"))
    write(out/"external-audit.json", report)
    print(reports, totals, report["agreement_f1"])


def restore(root, directory):
    texts = {k: read_external(root, k) for k in SOURCES if k != "scanpatch_test"}
    for kind in ("consensus", "disputed"):
        with (root/f"{kind}.jsonl").open("x", encoding="utf-8") as f:
            for r in rows(directory / f"external-{kind}.jsonl"):
                text = texts[r["source"]][r["row"]]
                if sha(text) != r["sha256"]:
                    raise ValueError("Text checksum mismatch")
                print(json.dumps(dict(**r, text=text), ensure_ascii=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--previous", type=Path, help="directory with the two earlier external inputs")
    group.add_argument("--merge", type=Path, help="publish offset-only annotations to this directory")
    group.add_argument("--restore", type=Path, help="reconstruct annotated texts from offsets and pinned sources")
    args = p.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    if args.merge:
        merge(args.work, args.merge)
    elif args.restore:
        restore(args.work, args.restore)
    else:
        prepare(args.work, args.previous)
