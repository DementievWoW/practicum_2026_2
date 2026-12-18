"""Reassign values within the same distribution, preserving positive field layouts and negatives."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import cpu90_unseen as source
from cpu90_diversity import fingerprint
from cpu90_external_overlap import digest, norm
from cpu90_sol_audit import save
from cpu90_rephrase import variants


def assigned(known,revised):
    # For each of the 16 themes, rotate every profile by two template families.
    # Optional fields present in only one of the five templates rotate within that
    # family, preserving the exact multiset of typed values over the whole panel.
    replacement = {}
    for g,block in enumerate(source.SCENES.strip().split("\n\n")):
        topic,*lines = block.splitlines()
        order = list(range(20))
        random.Random(source.SEED+g).shuffle(order)
        common = set.intersection(*[{key for mark,key in source.FIELD.findall(line.split(" ~ ")[0])
                                     if mark == "@"} for line in lines])
        for pos,i in enumerate(order):
            f = source.produce(i)
            other = source.produce(order[(pos+8)%20])
            pattern = lines[pos//4].split(" ~ ")[0]
            key = source.render(pattern,f)["text"]
            nearby = source.produce(order[4*(pos//4)+(pos+1)%4])
            replacement[key] = {label:(other if k in common else nearby)[k]
                                for k,label in source.TYPES.items()}
    for old,batch in (("swap",known),("rewrite_swap",revised)):
        result = []
        for original,row in zip(known,batch,strict=True):
            if not row["entities"]:
                result.append(row)
                continue
            values = replacement[original["text"]]
            t = row["text"]
            end,text,entities = 0,"",[]
            for e in row["entities"]:
                text += t[end:e["start"]]
                value = values[e["type"]]
                if value == t[e["start"]:e["end"]]:
                    raise ValueError("Field was not swapped")
                entities.append(dict(e,start=len(text),end=len(text)+len(value)))
                text += value
                end = e["end"]
            changed = dict(row,text=text+t[end:],entities=entities)
            if fingerprint(row)[1] != fingerprint(changed)[1]:
                raise ValueError("Template changed")
            result.append(changed)
        assert len({r["text"] for r in result}) == len(result) == 440
        assert sum(len(r["entities"]) for r in result) == 1068
        def inventory(items):
            return Counter(pair for r in items for pair in fingerprint(r)[2])
        assert inventory(result) == inventory(batch)
        yield old,result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    folder = p.parse_args().out
    original,rewrite = variants()
    inputs = {norm(r["text"]) for r in original+rewrite}
    info = {}
    for name,batch in assigned(original,rewrite):
        assert not any(norm(r["text"]) in inputs for r in batch if r["entities"])
        path = folder/(name+".jsonl")
        with path.open("x",encoding="utf-8") as f:
            for record in batch:
                print(json.dumps(record,ensure_ascii=False),file=f)
        info[name] = dict(sha256=digest(path), rows=len(batch), entities=1068,
                          fixed_negatives=120, changed_positive_texts=320)
    save(folder/"swap-manifest.json",dict(files=info,code=digest(Path(__file__))))
