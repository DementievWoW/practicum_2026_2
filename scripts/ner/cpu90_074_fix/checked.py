"""Observe the synthetic document route and validate its actual output."""
import ast
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
import io
import re
import subprocess
from unittest.mock import patch
from xml.etree import ElementTree as ET
import cpu90_pages as pages
from PIL import Image

NER = Path(__file__).resolve().parents[1]

tree = ast.parse((NER/"v3_ocr.py").read_text())
envelope = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_envelope")
envelope_ns = {}
exec(compile(ast.Module(body=[envelope], type_ignores=[]), "v3_ocr.py", "exec"), envelope_ns)
v3_ocr = SimpleNamespace(_envelope=envelope_ns["_envelope"])


def load_function(name, namespace, cls=None):
    tree = ast.parse((NER/"cpu90_runtime.py").read_text())
    nodes = tree.body
    if cls:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "cpu90_runtime.py", "exec"), namespace)
    return namespace[name]


def route(xml, raster, size, mutate=None):
    events, layers, hist, seen = [], [], [], []
    ns = dict(Image=Image, io=io, chain=chain, v3_ocr=v3_ocr)
    ns["project"] = load_function("project", ns)
    image = load_function("image", ns, "Detector")
    parse, histogram = pages.parse_layer, Image.Image.histogram

    def transport(cmd, **kwargs):
        assert cmd[0] in ("pdftoppm", "pdftotext") and cmd[cmd.index("-r")+1] == "150"
        events.append(cmd[0])
        return SimpleNamespace(returncode=0, stdout=raster if cmd[0]=="pdftoppm" else xml)

    def observe(raw, *args):
        assert raw == xml
        value = parse(raw, *args)
        if mutate in ("074.01", "074.11", "074.26") and value:
            text, positions = value
            positions = list(positions)
            if mutate == "074.01":
                x,y,r,b = positions[-1]
                positions[-1] = (x+1,y,r+1,b)
            elif mutate == "074.11":
                positions[0] = (0,*positions[0][1:])
            else:
                positions = [None if q is None else (q[0]-8,q[1],q[2]-8,q[3]) for q in positions]
            value = text, positions
        layers.append(value)
        return value

    def read(raw, w, h, scan):
        assert raw == raster and (w,h) == size and scan == (min(size)>=800)
        events.append("stub")
        return "", []

    def spans(text, document_page, ocr):
        assert document_page and ocr == (layers[0] is None)
        return [(m.start(),m.end(),dict(word=i)) for i,m in enumerate(re.finditer(r"\S+",text))]

    cover = pages.covers_ink

    def observe_cover(raw, rects):
        actual = list(rects)
        if mutate == "073.11" and actual[0][0] == 68:
            actual[1] = tuple(v-d for v,d in zip(actual[1], (8,0,8,0)))
        seen.append(dict(input=list(rects), actual=actual))
        return cover(raw, actual)

    def observe_hist(im, *args, **kwargs):
        counts = histogram(im,*args,**kwargs)
        hist.append(sum(counts[:150]))
        return counts

    ns["subprocess"] = SimpleNamespace(run=transport, PIPE=subprocess.PIPE)
    ns["cpu90_orientation"] = SimpleNamespace(read=read)
    ns["cpu90_pages"] = pages
    # image() reads cpu90_pages from its globals at call time.
    with (patch.object(pages,"subprocess",SimpleNamespace(run=transport)),
          patch.object(pages,"parse_layer",observe), patch.object(pages,"covers_ink",observe_cover),
          patch.object(Image.Image,"histogram",observe_hist)):
        result = image(SimpleNamespace(spans=spans), Path("synthetic.pdf"), 0)
    assert events[:2] == ["pdftoppm","pdftotext"]
    assert events[2:] == (["stub"] if layers[0] is None else [])
    entities = result["entities"]
    assert [v["word"] for v in entities] == list(range(len(entities)))
    return layers[0], [v["bbox"] for v in entities], dict(events=events, ink=seen, histogram=hist)
