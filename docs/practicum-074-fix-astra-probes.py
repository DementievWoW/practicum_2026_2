"""Inject independent faults at parser/ink boundaries in an extracted 074 fix."""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "scripts/ner/cpu90_074_fix"))
import experiment
import checked
pages = checked.pages
parse = pages.parse_layer
cover = pages.covers_ink
evidence = root / "docs/evidence/practicum-074-fix/xml"
for case in ("074.01", "074.11", "074.26", "073.11"):
    raw_case = (evidence / (case+".xml")).read_bytes() if case.startswith("074") else None
    hit = []
    def bad_parse(raw, *args):
        value = parse(raw, *args)
        if raw == raw_case and value:
            text, positions = value
            positions = list(positions)
            if case == "074.01":
                x,y,r,b = positions[-1]
                positions[-1] = (x+1,y,r+1,b)
            elif case == "074.11":
                positions[0] = (0,*positions[0][1:])
            else:
                positions = [None if q is None else (q[0]-8,q[1],q[2]-8,q[3]) for q in positions]
            hit.append(True)
            return text, positions
        return value
    def bad_cover(raw, rects):
        if case == "073.11" and rects[0][0] == 68:
            rects = list(rects)
            rects[1] = tuple(v-d for v,d in zip(rects[1], (8,0,8,0)))
            hit.append(True)
        return cover(raw,rects)
    with tempfile.TemporaryDirectory() as tmp:
        with patch.object(pages,"parse_layer",bad_parse), patch.object(pages,"covers_ink",bad_cover):
            try:
                experiment.run(Path(tmp))
            except AssertionError as exc:
                assert hit, (case, "failure before mutation")
                print(case, "rejected", repr(exc.args))
            else:
                raise AssertionError((case, "undetected"))

# Fault after parsing, in the actual Detector.image -> project output path.
load = checked.load_function
hit = []
def bad_load(name, namespace, cls=None):
    fn = load(name, namespace, cls)
    if name != "project":
        return fn
    def bad_project(spans, text, boxes, *args, **kwargs):
        result = fn(spans, text, boxes, *args, **kwargs)
        if len(boxes) > 120 and boxes[0] and boxes[0][0] == 108:
            result = [dict(v, bbox=[v["bbox"][0]-8,v["bbox"][1],
                                    v["bbox"][2]-8,v["bbox"][3]]) for v in result]
            hit.append(True)
        return result
    return bad_project
with tempfile.TemporaryDirectory() as tmp, patch.object(checked,"load_function",bad_load):
    try:
        experiment.run(Path(tmp))
    except AssertionError as exc:
        assert hit
        print("project output rejected",repr(exc.args))
    else:
        raise AssertionError("undetected project output mutation")
