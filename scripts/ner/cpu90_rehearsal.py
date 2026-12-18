"""CPU-only controlled fine-tuning of the frozen sparse tagger with paired training batches."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import cycle_lex
import lexv2
from cpu90_context_pilot import TRAIN, OUT as PRIOR
from cpu90_external_overlap import rows, norm, digest, CONTROLS, BASE, ROOT
from cpu90_label_consistency import corrected_rows

OUT = PRIOR.parent / "cpu90-20"
SOURCE = TRAIN.parent / "sparse.pt"
TYPES = {"cvv": "КАРТА_CVV", "pin": "КАРТА_PIN", "ip": "IP", "mac": "MAC", "gps": "ГЕОЛОКАЦИЯ"}
OTHER = {"otp", "ref", "other", "build", "hex", "size"}
SEEDS = (42, 127, 391)
MODES = ("original", "corrected", "expanded")
BATCH = 128
EPOCHS = 2


def examples():
    # Keep identical strings in contrasting roles. Do not reuse templates from evaluation.
    seen = set()
    for name in ("card", "tech"):
        templates = json.loads((OUT / (name+"training.json")).read_text())
        for j, t in enumerate(templates):
            m, = re.finditer(r"\{([a-z]+)\}", t)
            k = m[1]
            if k not in TYPES and k not in OTHER:
                raise ValueError(k)
            for i in range(24):
                rng = random.Random(90112000+i)
                digits = f"{(163+i*157)%1000:03d}"
                pin = f"{(1391+i*353)%10000:04d}"
                ip = f"{('203.0.113', '192.0.2', '198.51.100')[i%3]}.{8+7*i}"
                mac = "02:" + ":".join(f"{rng.randrange(256):02x}" for _ in range(5))
                lat, lon = rng.uniform(2, 65), rng.uniform(4, 90)
                geo = f"{lat:.5f}, {lon:.5f}"
                coords = [geo, f"{lat:.5f} N {lon:.5f} E", f"N{lat:.5f} E{lon:.5f}"][i%3]
                values = dict(cvv=digits, pin=pin, otp=pin, other=digits, ref=digits,
                              ip=ip, build=ip, mac=mac, hex=mac, gps=coords, size=geo)
                value = values[k]
                text = t[:m.start()]+value+t[m.end():]
                if norm(text) in seen or "{" in text or "}" in text:
                    raise ValueError("Invalid training example")
                seen.add(norm(text))
                entities = [] if k in OTHER else [dict(type=TYPES[k], start=m.start(), end=m.start()+len(value))]
                family = f"aug20-{name}-{j:02d}"
                yield dict(id=f"{family}-{i:02d}", family_id=family, text=text, entities=entities)


def dataset(out):
    more = list(examples())
    pilot = PRIOR / "pilot.jsonl"
    if digest(pilot) != json.loads((PRIOR / "pilot-manifest.json").read_text())["sha256"]:
        raise ValueError("Pilot file changed")
    new = more + list(rows(pilot))
    keys = {norm(r["text"]) for r in new}
    checks = [TRAIN, *(BASE / f for f in CONTROLS), ROOT/"extracted/example_dataset/public/input/text_input.jsonl"]
    overlap = {str(f.relative_to(ROOT)):sum(norm(r["text"]) in keys for r in rows(f)) for f in checks}
    if len(keys) != len(new) or any(overlap.values()):
        raise ValueError(overlap)
    with (out/"additional.jsonl").open("x", encoding="utf-8") as handle:
        for record in more:
            print(json.dumps(record, ensure_ascii=False), file=handle)
    return new, dict(extra=len(more), pilot=len(new)-len(more), empty=sum(not r["entities"] for r in new),
                     overlap=overlap, families=len({r["family_id"] for r in new}),
                     extra_sha=digest(out/"additional.jsonl"), pilot_sha=digest(pilot))


def prepare(out):
    new, meta = dataset(out)
    ids = {r["id"] for r in rows(PRIOR / "city-patches.jsonl")}
    old = {r["id"]:r for r in rows(TRAIN) if r["id"] in ids}
    patches, replay = [], []
    # Exclude old copies of correction rows from the common rehearsal stream.
    rng = random.Random(9020)
    target = BATCH*128 - len(ids)
    n = 0
    for r in corrected_rows():
        if r["id"] in ids:
            patches.append(r)
            continue
        n += 1
        if len(replay) < target:
            replay.append(r)
        else:
            pos = rng.randrange(n)
            if pos < target:
                replay[pos] = r
    if len(patches) != len(ids):
        raise ValueError("Patch selection changed")
    pre = [old[r["id"]] for r in patches]
    classes = {label:i for i,label in enumerate(lexv2.LABELS)}
    def encode(data):
        return [cycle_lex.item(row, classes) for row in data]
    shared = encode(replay)
    raw, clean = encode(pre), encode(patches)
    augmented = encode(new)
    items = {"original": raw+shared, "corrected": clean+shared,
             "expanded": clean+shared[:-len(new)]+augmented}
    meta.update(train_sha=digest(TRAIN), base_sha=digest(SOURCE), fixed=len(patches), steps=128*EPOCHS,
                seeds=SEEDS, modes=MODES, epochs=EPOCHS, batch=BATCH, learning_rate=0.0005,
                n_per_epoch=len(items["original"]), device="cpu",
                replay_sha=hashlib.sha256(json.dumps([r["id"] for r in replay]).encode()).hexdigest())
    if meta["base_sha"] != "6a97239c0b1e4878aea2ed2ebd84e5433b4da5b3c1df31b36a352931b901a473":
        raise ValueError("Unexpected baseline")
    with (out/"training.json").open("x") as f:
        print(json.dumps(meta, indent=2), file=f)
    return items


def train(job):
    mode, seed, out = job
    start = time.monotonic()
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = random.Random(seed)
    state = torch.load(SOURCE, map_location="cpu", weights_only=True)
    model = lexv2.build("sparse").cpu()
    model.load_state_dict(state["weights"])
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    items = DATA[mode]
    order = list(range(len(items)))
    rng.shuffle(order)
    order.sort(key=lambda i:len(items[i][-1]))
    batches = [order[i:i+BATCH] for i in range(0,len(order),BATCH)]
    losses = []
    for epoch in range(EPOCHS):
        rng.shuffle(batches)
        total = 0.
        for batch in batches:
            x,c,y = [pad_sequence(col,batch_first=True,padding_value=-100 if j==2 else 0)
                     for j,col in enumerate(zip(*(items[i] for i in batch),strict=True))]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(lexv2.forward(model,x,c).transpose(1,2),y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total += loss.item()
        losses.append(total/len(batches))
        print(mode, seed, epoch+1, losses[-1], round(time.monotonic()-start,1), flush=True)
    path = out / f"{mode}-{seed}.pt"
    with path.open("xb") as f:
        torch.save(dict(labels=lexv2.LABELS, weights=model.state_dict(), mode=mode, seed=seed,
                        losses=losses, manifest_sha=digest(out/"training.json")),f)
    return path.name, dict(losses=losses, seconds=time.monotonic()-start, sha=digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DATA = prepare(args.out)
    jobs = [(mode,seed,args.out) for seed in SEEDS for mode in MODES]
    with mp.get_context("fork").Pool(min(args.workers,len(jobs))) as pool:
        results = dict(pool.map(train,jobs))
    with (args.out/"checkpoints.json").open("x") as f:
        print(json.dumps(results,indent=2),file=f)
