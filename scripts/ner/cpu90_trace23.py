"""Replay CPU90-11b text candidate pools on the two open development panels."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import torch

import cpu90_runtime as rt
import pii_rules
import v3_fields
import v3_lexicon
import v3_run
import v6_restore as v6

PANELS = {"reviewed": "cpu90-20/reviewed.jsonl", "dev": "cpu90-23/dev.jsonl"}
GROUPED = (rt.cpu90_relations, rt.cpu90_answers, rt.cpu90_records, rt.cpu90_typography,
           rt.cpu90_scope, rt.cpu90_evidence, rt.cpu90_places, rt.cpu90_pairs)


@torch.inference_mode()
def trace(item):
    identifier, text = item
    sources, stages = {}, {}

    def record(name, actual):
        stages[name] = sorted(actual)
        return actual

    raw = list(pii_rules.scan(text))
    for name, candidates in (("rules", raw), ("fields", v3_fields.proposals(text, raw)),
                             ("lexicon", v3_lexicon.proposals(text, raw))):
        sources[name] = {v3_run.key(c) for c in candidates}
    protected = record("rules3", v6.rules3(text, raw))
    sources["e8"] = set(MODEL.engine._e8(text)) if text.strip() else set()
    sources["lex"] = set(MODEL.engine._sparse(text)) if text.strip() else set()
    engine = SimpleNamespace(_e8=lambda _: sources["e8"], _sparse=lambda _: sources["lex"])
    e8, lex = v6.evidence(text, engine, MODEL.verifier, MODEL.categories, protected)
    sources["eligible_e8"], sources["eligible_lex"] = set(e8), set(lex)
    base = record("v6", v6.c200.select(protected, e8, lex, v6.ORIGINAL_THRESHOLDS, "sparse"))
    base = record("precision", {s for s in rt.cpu90_precision.refine(text, base, protected)
                                if s[2] in MODEL.categories})
    sources["context"] = set(rt.cpu90_context.proposals(text))
    record("context", rt.cpu90_context.extend(text, base))
    sources["links"] = set(rt.cpu90_links.linked(text))
    current = record("publish", rt.publish(text, base))
    sources["prose"] = set(rt.cpu90_prose.proposals(text))
    current = record("prose", rt.cpu90_prose.extend(text, current))
    for module in GROUPED:
        name = module.__name__.removeprefix("cpu90_")
        proposals = list(module.candidates(text))
        sources[name] = {s for _, s in proposals}
        current = record(name, module.apply(text, current, proposals))
    for module in rt.FIELD_STAGES:
        name = module.__name__.removeprefix("cpu90_")
        before = set(current)
        current = record(name, module.extend(text, current))
        # Capture rewrites even when the stage has no public candidate generator.
        sources[name] = set(current) - before
        if hasattr(module, "candidates"):
            translation = getattr(module, "TRANSLATION", rt.cpu90_typography.TRANSLATION)
            sources[name].update(module.candidates(text.translate(translation)))
    return dict(id=identifier, final=sorted(current), sources={k: sorted(v) for k, v in sources.items()},
                stages=stages)


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def run(pool, root, name):
    ref = root / ("dev11/output/text_pred.jsonl" if name == "dev" else "reviewed/paired.jsonl")
    expected = {}
    for row in rows(ref):
        entities = row["entities"] if name == "dev" else row["capture"]["text_ref"]
        if row["id"] in expected:
            raise ValueError(f"Duplicate reference {row['id']}")
        expected[row["id"]] = [(e["start"], e["end"], e["type"]) for e in entities]
    inputs = ((r["id"], r["text"]) for r in rows(rt.ARTIFACTS / "ml_scraber" / PANELS[name]))
    dest = root / f"{name}-trace23.jsonl"
    count = len(expected)
    with dest.open("x", encoding="utf-8") as out:
        for result in pool.imap(trace, inputs, chunksize=8):
            if expected.pop(result["id"]) != result["final"]:
                raise ValueError(f"Different prediction {name} {result['id']}")
            print(json.dumps(result, ensure_ascii=False, separators=(",", ":")), file=out)
    if expected:
        raise ValueError(f"Missing {len(expected)} references")
    print(f"{dest}: {count} matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=rt.available_cpus())
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODEL = rt.Detector()
    with mp.get_context("fork").Pool(args.workers) as workers:
        for panel in PANELS:
            run(workers, args.work, panel)
