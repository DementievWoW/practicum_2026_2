"""Synthetic XML and pixel masks for 074. No OCR or external processes."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
from fractions import Fraction as F
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

NER = Path(__file__).resolve().parents[1]
ROOT = NER.parents[1]
sys.path.insert(0, str(NER))
import cpu90_pages as pages

def digest(data):
    return sha256(data).hexdigest()

def decimal(v):
    v = F(v)
    return str(Decimal(v.numerator) / Decimal(v.denominator))

def xml(size, boxes, literals):
    root = ET.Element("html")
    page = ET.SubElement(root, "page", width=decimal(size[0]), height=decimal(size[1]))
    for i, (box, literal) in enumerate(zip(boxes, literals, strict=True)):
        if i % 30 == 0:
            line = ET.SubElement(page, "line")
        w = ET.SubElement(line, "word", dict(zip(("xMin","yMin","xMax","yMax"), map(decimal,box))))
        w.text = literal
    return ET.tostring(root, encoding="utf-8")

def mask(size, boxes):
    im = Image.new("1", size)
    draw = ImageDraw.Draw(im)
    for x,y,r,b in boxes:
        assert all(F(v).denominator == 1 for v in (x,y,r,b))
        draw.rectangle((int(x),int(y),int(r)-1,int(b)-1),fill=1)
    return im

def png(im):
    stream = io.BytesIO()
    im.save(stream, format="PNG")
    return stream.getvalue()

def score(a,b):
    # Binary pixels, count using histogram of 8-bit intersection/union.
    from PIL import ImageChops
    x,y = a.convert("L"),b.convert("L")
    common = ImageChops.darker(x,y).histogram()[255]
    union = ImageChops.lighter(x,y).histogram()[255]
    return dict(intersection=common,union=union,iou=str(F(common,union)))

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    (out/"xml").mkdir(exist_ok=True)
    (out/"masks").mkdir(exist_ok=True)
    plan = json.loads((ROOT/"docs/practicum-074-plan.json").read_text())
    base = [(x,y,x+4,y+8) for y in range(100,260,40) for x in range(100,1000,30)]
    results = {}
    for c in plan["primary"] + plan["supplementary"]:
        key, row = c["id"], c["row"]
        size = tuple(c["raster_px"])
        boxes = [list(map(F,b)) for b in base]
        boxes[0] = list(map(F,c["probe_box_px"]))
        if row == 6:
            dx,dy = boxes[0][0]-100,boxes[0][1]-100
            boxes = [(x+dx,y+dy,r+dx,b+dy) for x,y,r,b in base]
        raw = xml(c["xml_page_pt"],boxes,["I"]*120)
        (out/"xml"/(key+".xml")).write_bytes(raw)
        source = mask(size,base)
        mask_data = png(source)
        name = "source-"+c["style"]+".png"
        (out/"masks"/name).write_bytes(mask_data)
        with patch.object(pages,"covers_ink",side_effect=AssertionError("unexpected short branch")) as ink:
            parsed = pages.parse_layer(raw,*size,mask_data)
            assert ink.call_count == 0
        accepted = parsed is not None
        assert accepted == c["expected_layer"], key
        actual = [abs(float(ET.fromstring(raw).find("page").get(k))*150/72-n)
                  for k,n in zip(("width","height"),size)]
        size_ok = max(actual)<=2
        bounds_ok = all(-2<=float(b[j])<float(b[j+2])<=size[j]+2 for b in boxes for j in (0,1))
        assert size_ok==c["expected_size_ok"] and bounds_ok==c["expected_word_bounds_ok"]
        if accepted:
            text, positions = parsed
            assert text == "\n".join([" ".join(["I"]*30)]*4)
            assert len(positions)==len(text)
        record = dict(accepted=accepted,size_ok=size_ok,word_bounds=bounds_ok,
                      bounds_checked_by_parser=size_ok,page_error_abs_px=actual,
                      first=list(map(str,boxes[0])),xml_sha256=digest(raw),
                      source_sha256=digest(mask_data),ink_calls=0)
        if c["mask_iou"] is not None:
            if row==6:
                target = mask(size,boxes)
                (out/"masks"/(key+".png")).write_bytes(png(target))
            else:
                target = source
            value = score(source,target)
            assert value["iou"]==c["mask_iou"]
            assert (F(value["iou"])>=F(1,2)) == c["expected_mask_pass"]
            record["mask"] = value
            if row==6:
                for a,b in zip(base,boxes,strict=True):
                    x,y,r,t = a
                    u,v,s,z = b
                    common=max(0,min(r,s)-max(x,u))*max(0,min(t,z)-max(y,v))
                    assert common==0
                record["paired_zero"]=120
                record["stationary_control"]=score(source,source)
        results[key]=record
    assert len(results)==75
    results["short"] = short_controls()
    results["negative"] = negative_controls(plan, base)
    (out/"results.json").write_text(json.dumps(results,sort_keys=True,indent=2)+"\n")

def short_controls():
    folder = ROOT/"docs/evidence/practicum-073-fix"
    result = {}
    for key in ("073.11","073.16"):
        raw = (folder/"png"/(key+".png")).read_bytes()
        tree = ET.parse(folder/"xml"/(key+".xml"))
        page = tree.find(".//{*}page")
        size = [page.get("width"),page.get("height")]
        words = [tuple(F(w.get(k)) for k in ("xMin","yMin","xMax","yMax"))
                 for w in page.iterfind(".//{*}word")]
        literals = [w.text for w in page.iterfind(".//{*}word")]
        assert len(words)==2
        variants = {}
        for dx,dy in ((0,0),(8,0)):
            moved = [(x+dx,y+dy,r+dx,b+dy) for x,y,r,b in words]
            with Image.open(io.BytesIO(raw)) as image:
                pixels = image.convert("L")
            total = sum(pixels.histogram()[:150])
            assert total == 10000
            erase = ImageDraw.Draw(pixels)
            for x,y,r,b in moved:
                margin = max(2, round(F(35,100)*(b-y)))
                erase.rectangle(tuple(map(int,(x-margin,y-margin,r+margin,b+margin))),fill=255)
            residual = sum(pixels.histogram()[:150])
            assert residual == (300 if key=="073.11" else 301) + (48 if dx else 0)
            # xml() uses the 30-word grid convention, so construct two lines here.
            root=ET.Element("html")
            p=ET.SubElement(root,"page",width=size[0],height=size[1])
            for box,literal in zip(moved,literals,strict=True):
                line=ET.SubElement(p,"line")
                ET.SubElement(line,"word",dict(zip(("xMin","yMin","xMax","yMax"),map(decimal,box)))).text=literal
            with patch.object(pages,"covers_ink",wraps=pages.covers_ink) as ink:
                parsed=pages.parse_layer(ET.tostring(root),1800,600,raw)
                assert ink.call_count==1
            keep=parsed is not None
            expected=(key=="073.11" and dx==0)
            assert keep==expected, (key,dx,keep)
            variants[str(dx)]=dict(accepted=keep,ink_calls=1,total=total,residual=residual)
        result[key]=variants
    return result

def negative_controls(plan,base):
    # Test alternative rules against the same source cases, one at a time.
    checks={}
    for name in ("truncate","start_only","norm","double_scale","clip","mask_accept"):
        caught=[]
        for c in plan["primary"]+plan["supplementary"]:
            d=F(c["delta_px"])
            size=[F(v)*F(25,12) for v in c["xml_page_pt"]]
            page=c["raster_px"]
            box=list(map(F,c["probe_box_px"]))
            size_ok=all(abs(a-b)<=2 for a,b in zip(size,page))
            word_ok=all(-2<=box[j]<box[j+2]<=page[j]+2 for j in range(2))
            normal=size_ok and word_ok
            if name=="truncate":
                mutant=all(int(abs(a-b))<=2 for a,b in zip(size,page)) and word_ok
            elif name=="start_only":
                mutant=size_ok and all(-2<=box[j]<=page[j]+2 for j in range(2))
            elif name=="norm":
                mutant=sum((a-b)**2 for a,b in zip(size,page))<=4 and word_ok
            elif name=="double_scale":
                mutant=all(abs(a*F(25,12)-b)<=2 for a,b in zip(size,page)) and word_ok
            elif name=="clip":
                clipped=[max(F(0),v) if j<2 else min(F(page[j-2]),v) for j,v in enumerate(box)]
                mutant=size_ok and all(-2<=clipped[j]<clipped[j+2]<=page[j]+2 for j in range(2))
            else:
                if c["row"]!=6:
                    continue
                normal=c["expected_mask_pass"]
                mutant=True
            if mutant!=normal:
                caught.append(c["id"])
        assert caught, name
        checks[name]=caught
    return checks

if __name__=="__main__":
    run(Path(sys.argv[1]))
