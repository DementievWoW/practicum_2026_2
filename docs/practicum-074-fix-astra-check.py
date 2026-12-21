"""Independent checks of the extracted 074 fix evidence. No external processes."""
import json
import math
import sys
from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as ET
from PIL import Image, ImageChops, ImageDraw

root = Path(sys.argv[1])
e = root / "docs/evidence/practicum-074-fix"
plan = json.loads((root / "docs/practicum-074-plan.json").read_text())
results = json.loads((e / "results.json").read_text())
cases = plan["primary"] + plan["supplementary"]
keys = ("xMin", "yMin", "xMax", "yMax")
counts = dict(cards=0, accepted=0, rejected=0, output_boxes=0, pairs=0, short=0)

def words(path):
    return [tuple(F(w.attrib[k]) for k in keys)
            for w in ET.parse(path).findall(".//{*}word")]

def pixelmask(size, boxes):
    im = Image.new("L", size)
    draw = ImageDraw.Draw(im)
    for x,y,r,b in boxes:
        draw.rectangle((x,y,r-1,b-1), fill=255)
    return im

def compare(a,b):
    return (ImageChops.darker(a,b).histogram()[255],
            ImageChops.lighter(a,b).histogram()[255])

for case in cases:
    key = case["id"]
    size = tuple(case["raster_px"])
    record = results[key]
    boxes = words(e / "xml" / (key+".xml"))
    assert len(boxes) == 120
    page = ET.parse(e / "xml" / (key+".xml")).find(".//page")
    size_ok = all(abs(float(page.attrib[k])*150/72-v)<=2
                  for k,v in zip(("width","height"),size))
    bounds = all(-2 <= b[i] < b[i+2] <= size[i]+2
                 for b in boxes for i in range(2))
    if not size_ok:
        expected = False
    elif not bounds:
        expected = False
    else:
        expected = True
    assert record["accepted"] == expected
    counts["cards"] += 1
    counts["accepted" if expected else "rejected"] += 1
    if not expected:
        assert record["projection"] == []
        continue
    rounded = [(math.floor(x),math.floor(y),math.ceil(r),math.ceil(b))
               for x,y,r,b in boxes]
    positions = [part for i,b in enumerate(rounded)
                 for part in ((None,list(b)) if i else (list(b),))]
    assert record["parser_positions"] == positions, key
    projected = [[max(0,x),max(0,y),min(size[0],r),min(size[1],b)]
                 for x,y,r,b in rounded]
    assert record["projection"] == projected, key
    counts["output_boxes"] += len(projected)
    if case["row"] == 6:
        source = Image.open(e / "masks" / ("source-"+case["style"]+".png")).convert("L")
        moved = Image.open(e / "masks" / (key+".png")).convert("L")
        assert ImageChops.difference(moved,pixelmask(size,projected)).getbbox() is None
        assert compare(source,moved) == (0,7680)
        fixed = words(e / "xml" / (key+"-stationary.xml"))
        assert len(fixed) == 120
        fixedmask = pixelmask(size,[tuple(map(int,b)) for b in fixed])
        assert compare(source,fixedmask) == (3840,3840)
        counts["pairs"] += 1

for key in ("073.11","073.16"):
    folder = root / "docs/evidence/practicum-073-fix"
    boxes = words(folder / "xml" / (key+".xml"))
    for shift in (0,8):
        im = Image.open(folder / "png" / (key+".png")).convert("L")
        draw = ImageDraw.Draw(im)
        for x,y,r,b in boxes:
            m = max(2,round(F(35,100)*(b-y)))
            draw.rectangle(tuple(map(int,(x+shift-m,y-m,r+shift+m,b+m))),fill=255)
        residual = sum(im.histogram()[:150])
        assert residual == results["short"][key][str(shift)]["residual"]
        counts["short"] += 1
print(json.dumps(counts,sort_keys=True))
