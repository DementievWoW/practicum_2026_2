"""Paired continued training from the identical 70-class tiny2 checkpoint."""

import hashlib
import json
import random
from argparse import Namespace

import cycle_bert
import torch
from cycle_eval import BASE, score
from lex_run import benchmark

OUT = BASE.parent / "hard-c4" / "experiment"
INITIAL = BASE / "bert/tiny2-70"


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def split(rows):
    rng = random.Random(42)
    families = sorted({r["family_id"] for r in rows})
    held = set()
    for domain in sorted({s.split("/")[0] for s in families}):
        held.update(rng.sample([s for s in families if s.startswith(domain + "/")], 4))
    train = [r for r in rows if r["family_id"] not in held]
    test = [r for r in rows if r["family_id"] in held]
    assert len(train) == 8000 and len(test) == 2000
    assert not {r["pair_id"] for r in train} & {r["pair_id"] for r in test}
    return train, test


def train():
    torch.set_num_threads(1)
    train_file = BASE / "data/train.jsonl"
    meta = json.loads((INITIAL / "metadata.json").read_text())
    assert hashlib.sha256(train_file.read_bytes()).hexdigest() == meta["train_sha256"]
    old = random.Random(42).sample(read(train_file), 16000)
    hard, held = split(read(OUT.parent / "pairs.jsonl"))
    OUT.mkdir(exist_ok=True)
    (OUT / "held.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in held)
    )
    for arm, rows in [("control", old), ("hard", old[:8000] + hard)]:
        target = OUT / arm
        target.mkdir(exist_ok=True)
        if (target / "tiny2-70/metadata.json").exists():
            raise FileExistsError(target)
        random.Random(123).shuffle(rows)
        (target / "train.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
        (target / "labels.json").write_bytes((BASE / "data/labels.json").read_bytes())
        cycle_bert.train(
            Namespace(
                model="tiny2",
                labels=70,
                device="cuda",
                epochs=2,
                seed=42,
                lr=3e-5,
                batch_size=32,
                max_length=512,
                initial=INITIAL,
                data=target,
                out=target,
                limit=None,
            )
        )
    labels = meta["labels"]
    sets = {
        "hard": held,
        "mixed": read(BASE / "mixed.jsonl"),
        "holdout": read(BASE / "data/holdout.jsonl"),
    }
    for arm, root in [
        ("initial", BASE / "bert"),
        ("control", OUT / "control"),
        ("hard", OUT / "hard"),
    ]:
        fn = cycle_bert.load(root, 70, "tiny2")
        result = {"cpu": benchmark(fn, sets["mixed"])}
        for key, rs in sets.items():
            preds = [fn(r["text"]) for r in rs]
            result[key] = {str(n): score(rs, preds, labels[:n]) for n in (51, 70)}
            if key == "hard":
                correct = [
                    p == {(e["start"], e["end"], e["type"]) for e in r["entities"]}
                    for r, p in zip(rs, preds, strict=True)
                ]
                assert all(
                    a["pair_id"] == b["pair_id"]
                    for a, b in zip(rs[::2], rs[1::2], strict=True)
                )
                result["exact_pairs"] = sum(
                    a and b for a, b in zip(correct[::2], correct[1::2], strict=True)
                )
            print(
                arm,
                key,
                result[key]["70"]["macro"],
                result[key]["70"]["empty_fp"],
                flush=True,
            )
        (OUT / f"{arm}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2)
        )


if __name__ == "__main__":
    train()
