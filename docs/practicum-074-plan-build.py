"""Build and validate the static 074 plan. No PDF, raster or OCR execution."""
from fractions import Fraction as F
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/practicum-074-plan.json"
AXES = {"A": "x", "B": "y", "C": "x", "D": "y", "E": "xy"}
SIZES = {"A": (1800,1200), "B": (1800,1200), "C": (1200,1800),
         "D": (1200,1800), "E": (1500,1500)}
VALUES = ("2", "-2.1", "-2", "-2.1", "2.1", "8")


def build_case(style, row, value, suffix=""):
    w,h = SIZES[style]
    axes = AXES[style]
    d = F(value)
    size = [F(w), F(h)]
    box = [F(100), F(100), F(104), F(108)]
    delta = [d if axis in axes else F(0) for axis in "xy"]
    if row <= 2:
        size = [v+q for v,q in zip(size,delta)]
    elif row in (3,4):
        for j,q in enumerate(delta):
            if q:
                box[j] = q
    elif row == 5:
        for j,q in enumerate(delta):
            if q:
                box[j+2] = F((w,h)[j])+q
    else:
        box = [box[j]+delta[j % 2] for j in range(4)]
    size_ok = all(abs(v-n)<=2 for v,n in zip(size,(w,h)))
    word_ok = all(-2<=box[j]<box[j+2]<=(w,h)[j]+2 for j in range(2))
    # Row 5 retains the base start, so only the end crosses the page.
    accepted = size_ok and word_ok
    # All rows use a long layer. The separate mask control uses 4x8 rectangles.
    # An 8 px translation on any selected axis makes the paired rectangles disjoint.
    iou = "0" if row == 6 else "1" if row in (1,2) and accepted else None
    def fmt(v):
        return str(v)  # exact rational strings
    return dict(id=f"074.{(row-1)*5+'ABCDE'.index(style)+1:02d}{suffix}",
                style=style, row=row, axes=axes, delta_px=fmt(d),
                raster_px=[w,h], xml_page_pt=[fmt(v*F(12,25)) for v in size],
                probe_box_px=list(map(fmt,box)), expected_size_ok=size_ok,
                expected_word_bounds_ok=word_ok, expected_layer=accepted,
                mask_iou=iou, expected_mask_pass=(row != 6) if row in (1,2,6) and accepted else None)


def build():
    primary=[build_case(s,row,VALUES[row-1]) for row in range(1,7) for s in AXES]
    # Supplementary symmetric boundaries and internal shift directions.
    extra=[]
    for s in AXES:
        for row, values in ((1,("-2","2.1")), (3,("2","-1.9")), (4,("2.1",)),
                            (5,("2","-2","-2.1")), (6,("-8",))):
            for value in values:
                # The primary row expectations vary with the value.
                extra.append(build_case(s,row,value, f"-{value}"))
    return dict(version=1, dpi=150, px_per_pt="25/12",
                base_words=dict(lines=4, words_per_line=30, literal="I",
                                origin=[100,100], step=[30,40], box_size=[4,8]),
                primary=primary, supplementary=extra)


def validate(plan):
    assert plan == build()
    cases=plan["primary"]
    assert len(cases)==30 and len({c["id"] for c in cases})==30
    for i,c in enumerate(cases,1):
        assert c["id"]==f"074.{i:02d}"
        assert c["expected_layer"] == (i<=5 or 11<=i<=15 or i>=26)
        assert c["expected_size_ok"] == (c["row"]!=2)
        assert c["expected_word_bounds_ok"] == (c["row"] not in (4,5))
        for pt,pix in zip(c["xml_page_pt"],c["raster_px"]):
            assert abs(F(pt)*F(25,12)-pix)<=F(21,10)
        if c["style"]=="E":
            assert c["axes"]=="xy"
    assert len(plan["supplementary"])==45
    for c in plan["supplementary"]:
        assert c["expected_layer"] == (c["expected_size_ok"] and c["expected_word_bounds_ok"])
    return len(cases)


if __name__=="__main__":
    if "--check" in sys.argv:
        print(f"Static cases checked: {validate(json.loads(OUT.read_text()))}")
    else:
        p=build()
        validate(p)
        OUT.write_text(json.dumps(p,ensure_ascii=False,indent=2)+"\n")
