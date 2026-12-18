"""Adjudicate two disagreements without modifying the original validation panel."""
import argparse
import json
from pathlib import Path

from cpu90_rehearsal import OUT, digest, rows
from cpu90_hold_audit import SHA


def reviewed():
    source = OUT / "hold.jsonl"
    if digest(source) != SHA:
        raise ValueError("Frozen panel changed")
    panel = list(rows(source))
    by_id = {r["id"]:r for r in panel}
    target = by_id["hold20-0008"]
    assert target["text"].startswith("Jay asked") and target["entities"][0]["start"] > 3
    target["entities"].insert(0, {"type":"ИМЯ","start":0,"end":3})
    ridge = by_id["hold20-0076"]
    assert ridge["text"][22:39] == "Wrenwhistle Ridge"
    assert ridge["entities"] == [{"type":"МЕСТОПОЛОЖЕНИЕ","start":22,"end":39}]
    return panel


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    folder = p.parse_args().out
    panel = reviewed()
    path = folder / "reviewed.jsonl"
    with path.open("x", encoding="utf-8") as f:
        for record in panel:
            print(json.dumps(record,ensure_ascii=False), file=f)
    meta = {"source_sha256": SHA, "generated_jsonl_sha256":digest(path),
            "unchanged_texts":all(a["text"]==b["text"] for a,b in zip(panel,rows(OUT/"hold.jsonl"),strict=True)),
            "classes":len({e["type"] for r in panel for e in r["entities"]}),
            "edits":[dict(id="hold20-0008", added=panel[[r["id"] for r in panel].index("hold20-0008")]["entities"][0])]}
    assert meta["unchanged_texts"]
    with (folder / "reviewed-manifest.json").open("x") as f:
        print(json.dumps(meta,ensure_ascii=False,indent=2),file=f)
