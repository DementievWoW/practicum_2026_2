"""Independent static verification of 074 coordinates and mask areas."""
from fractions import Fraction as F
from collections import Counter
import json
from pathlib import Path
import tempfile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
plan = json.loads((ROOT / "docs/practicum-074-plan.json").read_text())
AXES = dict(A="x", B="y", C="x", D="y", E="xy")
PAGES = dict(A=(1800,1200), B=(1800,1200), C=(1200,1800), D=(1200,1800), E=(1500,1500))
MAIN = ("2","-2.1","-2","-2.1","2.1","8")
EXTRA = {1:("-2","2.1"), 3:("2","-1.9"), 4:("2.1",), 5:("2","-2","-2.1"), 6:("-8",)}
BASE = [(x,y,x+4,y+8) for y in range(100,260,40) for x in range(100,1000,30)]


def cells(box):
    x,y,r,b = box
    assert all(v == int(v) for v in box)
    return {(i,j) for j in range(int(y),int(b)) for i in range(int(x),int(r))}


def mask_scores(rects):
    a = [cells(r) for r in BASE]
    b = [cells(r) for r in rects]
    paired = [F(len(x & y),len(x | y)) for x,y in zip(a,b)]
    x,y = set().union(*a),set().union(*b)
    return paired,F(len(x & y),len(x | y))


def verify(data):
    assert data["dpi"] == 150 and F(data["px_per_pt"]) == F(25,12)
    assert data["base_words"] == dict(lines=4,words_per_line=30,literal="I",
                                     origin=[100,100],step=[30,40],box_size=[4,8])
    expected = {}
    for row in range(1,7):
        for col,style in enumerate("ABCDE"):
            key = f"074.{(row-1)*5+col+1:02d}"
            for val in (MAIN[row-1], *EXTRA.get(row,())):
                suffix = "" if val == MAIN[row-1] else "-" + val
                expected[key+suffix] = (row,style,F(val),not suffix)
    assert len(data["primary"]) == 30 and len(data["supplementary"]) == 45
    seen, signatures, shifts = set(),set(),Counter()
    for group in ("primary","supplementary"):
        for c in data[group]:
            key = c["id"]
            assert key not in seen
            seen.add(key)
            row,s,d,primary = expected[key]
            assert primary == (group == "primary")
            assert (c["row"],c["style"],c["axes"],F(c["delta_px"])) == (row,s,AXES[s],d)
            page = PAGES[s]
            assert tuple(c["raster_px"]) == page
            axes = AXES[s]
            delta = [d if axis in axes else F(0) for axis in "xy"]
            size = tuple(F(p)*F(25,12) for p in c["xml_page_pt"])
            assert size == tuple(F(n)+(delta[j] if row <= 2 else 0) for j,n in enumerate(page))
            rects = []
            for i,base in enumerate(BASE):
                box = list(map(F,base))
                for j,q in enumerate(delta):
                    if not q:
                        continue
                    if row in (3,4) and i == 0:
                        box[j] = q
                    elif row == 5 and i == 0:
                        box[j+2] = page[j]+q
                    elif row == 6:
                        box[j] += q
                        box[j+2] += q
                rects.append(tuple(box))
            assert tuple(map(F,c["probe_box_px"])) == rects[0], key
            sig = (page,size,tuple(rects))
            assert sig not in signatures, key
            signatures.add(sig)
            size_ok = all(abs(size[j]-page[j])<=2 for j in range(2))
            bounds_ok = all(-2<=r[j]<r[j+2]<=page[j]+2 for r in rects for j in range(2))
            layer = size_ok and bounds_ok
            assert (size_ok,bounds_ok,layer) == (c["expected_size_ok"],c["expected_word_bounds_ok"],c["expected_layer"])
            if layer and row in (1,2,6):
                paired,union = mask_scores(rects)
                target = F(0 if row == 6 else 1)
                assert all(v == target for v in paired) and union == target
                assert F(c["mask_iou"]) == union and c["expected_mask_pass"] == (union>=F(1,2))
                shifts["shift" if row == 6 else "base"] += 1
            else:
                assert c["mask_iou"] is None and c["expected_mask_pass"] is None
    assert seen == set(expected) and len(signatures) == 75
    return dict(cards=len(seen),unique=len(signatures),mask_pairs=dict(shifts))


def short():
    cards = json.loads((ROOT/"docs/practicum-073-plan-fix.json").read_text())["cases"]
    result = {}
    for c in cards:
        if c["id"] not in ("073.11","073.16"):
            continue
        def inside(p,rs):
            x,y=p
            return any(a<=x<r and b<=y<t for a,b,r,t in rs)
        points = sorted(set().union(*(cells(r) for r in c["words"])),key=lambda p:(p[1],p[0]))
        ink = set(points[:c["dark_inside"]]) | {(x,0) for x in range(c["dark_outside"])}
        assert len(ink)==10000
        shifted = [(a+8,b,r+8,t) for a,b,r,t in c["expanded"]]
        residual = sum(not inside(p,shifted) for p in ink)
        original = sum(not inside(p,c["expanded"]) for p in ink)
        assert original == c["dark_outside"]
        assert residual == {"073.11":348,"073.16":349}[c["id"]]
        result[c["id"]] = dict(dx=8,dy=0,original=original,shifted=residual,
                               original_pass=original<=300,shifted_pass=residual<=300)
    assert len(result)==2
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    result = verify(plan)
    result["short"] = short()
    # Coherent mutations of metadata or coordinates must fail independently of the builder.
    import copy
    rejected = []
    for kind in ("lost_shift","pitch","clip","lost_y"):
        altered = copy.deepcopy(plan)
        if kind == "pitch":
            altered["base_words"]["step"][0]=8
        else:
            c = altered["primary"][{"lost_shift":25,"clip":10,"lost_y":29}[kind]]
            if kind == "lost_shift":
                c["probe_box_px"]=["100","100","104","108"]
            elif kind == "clip":
                c["probe_box_px"][0]="0"
            else:
                c["probe_box_px"]=["108","100","112","108"]
        try:
            verify(altered)
        except AssertionError:
            rejected.append(kind)
        else:
            raise AssertionError(kind)
    # Adjacent word overlap can hide in per-ID IoU.
    dense = [(100+8*i,100+40*j,104+8*i,108+40*j) for j in range(4) for i in range(30)]
    saved = BASE[:]
    BASE[:] = dense
    pairs,union = mask_scores([(a+8,b,r+8,t) for a,b,r,t in dense])
    assert all(v==0 for v in pairs) and union==F(29,31)
    BASE[:] = saved
    for width in (1,2,3):
        pairs,union = mask_scores([(a,b,a+width,t) for a,b,r,t in BASE])
        assert all(v==F(width,4) for v in pairs) and union==F(width,4)
        assert (union>=F(1,2)) == (width>=2)
    result["rejected"]=rejected
    result["dense_union_iou"]="29/31"
    result["thresholds"]=["1/4","1/2","3/4"]
    print(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2))
