"""Small synthetic page-layout experiment against a frozen CPU container."""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from PIL import Image, ImageChops, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "experiments/ner/ml_scraber/cpu90-08/layout.json"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
DPI = 150


def _ink_box(image, approximate):
    left, top, right, bottom = map(int, approximate)
    crop = image.convert("L").crop((left, top, right, bottom))
    ink = ImageChops.invert(crop).point(lambda pixel: 255 if pixel > 50 else 0)
    bounds = ink.getbbox()
    if bounds is None:
        raise ValueError("Reference glyphs are absent")
    return [left + bounds[0], top + bounds[1], left + bounds[2], top + bounds[3]]


def _page(size, lines, font_size=32, borders=()):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, font_size)
    gold = []
    for x, y, text, marked in lines:
        draw.text((x, y), text, font=font, fill="black", anchor="lt")
        for kind, value in marked:
            assert text.count(value) == 1
            index = text.index(value)
            start = x + font.getlength(text[:index])
            end = start + font.getlength(value)
            box = _ink_box(image, (start, y - 2, end + 1, y + font_size + 3))
            gold.append([kind, box])
    for border in borders:
        draw.line(border, fill=(90, 90, 90), width=2)
    return image, gold


def _field(x, y, label, kind, value):
    return x, y, f"{label} {value}", [(kind, value)]


def _rotate(image, gold, rotation):
    width, height = image.size
    operation = {
        90: Image.Transpose.ROTATE_90,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_270,
    }[rotation]
    result = []
    for kind, (x, y, r, b) in gold:
        if rotation == 90:
            box = [y, width-r, b, width-x]
        elif rotation == 180:
            box = [width-r, height-b, width-x, height-y]
        else:
            box = [height-b, x, height-y, r]
        result.append([kind, box])
    rotated = image.transpose(operation)
    # Verify the analytic coordinate mapping against the pixels after rotation.
    for _, box in result:
        assert _ink_box(rotated, box) == box
    return rotated, result


def _pdf_stream(data, dictionary=b""):
    return b"<< /Length " + str(len(data)).encode() + b" " + dictionary + b" >>\nstream\n" + data + b"\nendstream"


def _pdf(path, image):
    """Three pages: embedded raster, blank, and native ASCII text."""
    width, height = image.size
    pw, ph = width * 72 / DPI, height * 72 / DPI
    media = f"/MediaBox [0 0 {pw:.4f} {ph:.4f}]".encode()
    jpeg = io.BytesIO()
    image.save(jpeg, format="JPEG", quality=96, subsampling=0)
    contents = f"q {pw:.4f} 0 0 {ph:.4f} 0 0 cm /Im0 Do Q".encode()
    font_size = 18
    lines = [
        (56, 440, "Duplicate contact:", None, None),
        (56, 400, "Email: skyline@example.invalid", "EMAIL", "skyline@example.invalid"),
        (56, 364, "Email: skyline@example.invalid", "EMAIL", "skyline@example.invalid"),
        (56, 322, "Phone: +1 (202) 555-0196", "ТЕЛЕФОН", "+1 (202) 555-0196"),
    ]
    text = "\n".join(f"BT /F1 {font_size} Tf {x} {y} Td ({line.replace('(', chr(92)+'(').replace(')', chr(92)+')')}) Tj ET"
                     for x, y, line, _, _ in lines).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 5 0 R 7 0 R] /Count 3 >>",
        b"<< /Type /Page /Parent 2 0 R " + media +
        b" /Resources << /XObject << /Im0 9 0 R >> >> /Contents 4 0 R >>",
        _pdf_stream(contents),
        b"<< /Type /Page /Parent 2 0 R " + media + b" /Resources << >> /Contents 6 0 R >>",
        _pdf_stream(b""),
        b"<< /Type /Page /Parent 2 0 R " + media +
        b" /Resources << /Font << /F1 10 0 R >> >> /Contents 8 0 R >>",
        _pdf_stream(text),
        _pdf_stream(jpeg.getvalue(), f"/Type /XObject /Subtype /Image /Width {width} /Height {height} "
                    "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode".encode()),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
    ]
    data = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    index = len(data)
    data += f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{offset:010} 00000 n \n".encode() for offset in offsets)
    data += f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{index}\n%%EOF\n".encode()
    path.write_bytes(data)
    # Analytic font positions define independent regions; the rendered pixels
    # then determine the exact visible-ink reference for each printed value.
    rendered = _render_pdf(path, 2)
    gold = []
    scale = DPI / 72
    for x, y, line, kind, value in lines:
        if not kind:
            continue
        x1 = x + .6 * font_size * line.index(value)
        x2 = x1 + .6 * font_size * len(value)
        y1 = ph - y - font_size
        y2 = ph - y + .3 * font_size
        box = _ink_box(rendered, (x1*scale, y1*scale, x2*scale+1, y2*scale+1))
        gold.append([kind, box])
    return rendered.size, gold


def _render_pdf(path, index):
    raw = subprocess.check_output(["pdftoppm", "-r", str(DPI), "-f", str(index+1),
                                   "-l", str(index+1), "-singlefile", "-png", str(path)])
    return Image.open(io.BytesIO(raw)).convert("RGB")


def make(root):
    folder = root / "input/images"
    folder.mkdir(parents=True)
    (root / "input/text_input.jsonl").touch()
    gold = {}

    def record(identifier, index, family, size, regions):
        assert (identifier, index) not in gold
        for kind, (x, y, r, b) in regions:
            assert 0 <= x < r <= size[0] and 0 <= y < b <= size[1], (identifier, kind)
        gold[identifier, index] = {"family": family, "size": list(size), "gold": regions}

    def raster(identifier, family, image, regions, suffix=".png", **options):
        image.save(folder / (identifier + suffix), **options)
        record(identifier, 0, family, image.size, regions)

    columns, column_gold = _page((1650, 1000), [
        (50, 40, "CUSTOMER                    DISPATCH", []),
        _field(50, 150, "Email:", "EMAIL", "cedar@example.invalid"),
        _field(900, 150, "Phone:", "ТЕЛЕФОН", "+1 202 555 0175"),
        _field(50, 235, "IP:", "IP", "192.0.2.86"),
        _field(900, 235, "Логин:", "ЛОГИН", "mosaic_trial27"),
        _field(50, 320, "URL:", "URL", "https://desk.example.invalid"),
        _field(900, 320, "PIN карты:", "КАРТА_PIN", "7352"),
    ], font_size=30)
    raster("columns", "two_columns", columns, column_gold)

    table, table_gold = _page((1450, 950), [
        (50, 55, "Таблица технического обслуживания", []),
        (70, 165, "Почта", []),
        (630, 165, "plume@example.invalid", [("EMAIL", "plume@example.invalid")]),
        (70, 265, "Паспорт РФ / серия", []),
        (630, 265, "36 91", [("ПАСПОРТ_СЕРИЯ", "36 91")]),
        (70, 365, "Паспорт РФ / номер", []),
        (630, 365, "801379", [("ПАСПОРТ_НОМЕР", "801379")]),
        (70, 465, "MAC", []),
        (630, 465, "02:37:05:AB:19:0D", [("MAC", "02:37:05:AB:19:0D")]),
        (70, 565, "Токен", []),
        (630, 565, "trial_tA8nY2Pk30dH", [("ТОКЕН", "trial_tA8nY2Pk30dH")]),
    ], borders=[(40, y, 1370, y) for y in range(135, 636, 100)] +
               [(40, 135, 40, 635), (590, 135, 590, 635), (1370, 135, 1370, 635)])
    raster("table", "table", table, table_gold)
    raster("table-jpeg", "jpeg", table, table_gold, ".jpg", quality=55, subsampling=2)

    base, base_gold = _page((1000, 760), [
        (45, 50, "Проверка ориентирования", []),
        _field(45, 130, "Email:", "EMAIL", "compass@example.invalid"),
        _field(45, 200, "Телефон:", "ТЕЛЕФОН", "+1 202 555 0156"),
        _field(45, 270, "IP:", "IP", "203.0.113.184"),
        _field(45, 340, "Password:", "ПАРОЛЬ", "Slate!64_az"),
    ])
    raster("rotation-control", "rotation_control", base, base_gold)
    for angle in (90, 180, 270):
        im, regions = _rotate(base, base_gold, angle)
        raster(f"rotated-{angle}", f"rotation_{angle}", im, regions)

    scanned, scan_gold = _page((1450, 1100), [
        (35, 40, "Отсканированный учебный бланк", []),
        _field(35, 145, "Email:", "EMAIL", "quill@example.invalid"),
        _field(815, 145, "Phone:", "ТЕЛЕФОН", "+1 202 555 0187"),
        _field(35, 240, "Серия паспорта:", "ПАСПОРТ_СЕРИЯ", "75 19"),
        _field(815, 240, "Номер паспорта:", "ПАСПОРТ_НОМЕР", "781206"),
    ], font_size=28)
    pdf = folder / "multipage.pdf"
    native_size, native_gold = _pdf(pdf, scanned)
    raster_page = _render_pdf(pdf, 0)
    assert raster_page.size == scanned.size
    record("multipage", 0, "pdf_scan", scanned.size, scan_gold)
    empty_page = _render_pdf(pdf, 1)
    assert ImageChops.invert(empty_page.convert("L")).getbbox() is None
    record("multipage", 1, "pdf_blank", empty_page.size, [])
    record("multipage", 2, "pdf_text_repeated", native_size, native_gold)
    return gold


def _inside(inputs, output):
    # Container-only OCR comparison. Only PSM varies; the same frozen page
    # detector and box projection are shared. Production runs separately.
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, "/app/scripts/ner")
    import cpu90_runtime as runtime
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    detector = runtime.Detector()
    timings, recognition = {}, {}
    tasks = list(runtime.tasks(inputs))
    for psm in (6, 3):
        start = perf_counter()
        predictions, diagnostics = [], []
        for kind, path, index in tasks:
            assert kind == "img"
            pdf = path.suffix.lower() == ".pdf"
            if pdf:
                raw = subprocess.check_output([
                    "pdftoppm", "-r", str(DPI), "-f", str(index+1), "-l", str(index+1),
                    "-singlefile", "-png", str(path)])
            else:
                raw = path.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                width, height = im.size
            response = subprocess.run([
                "tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", str(psm),
                "-c", "hocr_char_boxes=1", "hocr"], input=raw,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            text, boxes = runtime.v3_ocr._parse_hocr(response.stdout.decode("utf-8"))
            spans = detector.spans(text, document_page=pdf)
            predicted = runtime.project(spans, text, boxes, width, height)
            predictions.append({"id": path.stem, "page": index, "entities": predicted})
            diagnostics.append({"id": path.stem, "page": index, "characters": len(text),
                                "mapped_characters": sum(box is not None for box in boxes),
                                "predictions": len(predicted)})
        timings[f"psm{psm}"] = perf_counter() - start
        recognition[f"psm{psm}"] = diagnostics
        (output / f"psm{psm}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions))
    (output / "psm-times.json").write_text(json.dumps(timings))
    (output / "recognition.json").write_text(json.dumps(recognition))


def score(gold, path):
    import v3_ocr as geometry
    from cpu90_contract import categories

    labels = categories()
    counters = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0.0]))
    page_count, false_alarm_pages = defaultdict(int), defaultdict(int)
    received = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["id"], row["page"]
        assert key in gold and key not in received
        received.add(key)
        expected = gold[key]
        predicted = []
        width, height = expected["size"]
        for item in row["entities"]:
            x, y, right, bottom = item["bbox"]
            assert 0 <= x < right <= width and 0 <= y < bottom <= height
            assert item["type"] in labels and item["category"] == labels[item["type"]]
            assert 0 <= item["confidence"] <= 1
            predicted.append([item["type"], item["bbox"]])
        for family in (expected["family"], "all"):
            geometry._score(counters[family], expected["gold"], predicted, geometry._iou, .5)
            page_count[family] += 1
            false_alarm_pages[family] += not expected["gold"] and bool(predicted)
    assert received == set(gold)
    report = {}
    for family, totals in sorted(counters.items()):
        summary = geometry._summary(totals)
        micro = summary["micro"]
        report[family] = {
            "pages": page_count[family], "Q_active": (
                mean(metric["q"] for metric in summary["per_class"].values())
                if summary["per_class"] else None),
            "TP": micro["matched"], "FP": micro["predicted"] - micro["matched"],
            "FN": micro["gold"] - micro["matched"],
            "mean_matched_iou": micro["mean_matched_iou"],
            "negative_page_fp": false_alarm_pages[family],
            "per_class": {
                kind: {"TP": metric["matched"], "FP": metric["predicted"] - metric["matched"],
                       "FN": metric["gold"] - metric["matched"], "Q": metric["q"]}
                for kind, metric in summary["per_class"].items()
            },
        }
    return report


def run(image, context, workers):
    with tempfile.TemporaryDirectory(prefix="cpu90-layout-") as directory:
        root = Path(directory)
        gold = make(root)
        output = root / "output"
        output.mkdir()
        container = ["docker", "--context", context, "run", "--rm", "--network", "none",
                     "--cpus", str(workers),
                     "--mount", f"type=bind,source={root / 'input'},target=/data/input,readonly",
                     "--mount", f"type=bind,source={output},target=/data/output"]
        startup = perf_counter()
        subprocess.run(container + [image, "python", "predict.py", "--input", "/data/input",
                                    "--output", "/data/output"], check=True)
        runtime_seconds = perf_counter() - startup
        startup = perf_counter()
        subprocess.run(container + [
            "--mount", f"type=bind,source={Path(__file__).resolve()},target=/app/scripts/ner/cpu90_layout.py,readonly",
            image, "python", "/app/scripts/ner/cpu90_layout.py", "--inside", "--workers", str(workers),
        ], check=True)
        comparison_seconds = perf_counter() - startup
        timing = json.loads((output / "psm-times.json").read_text())
        timing.update(runtime_start_to_exit=runtime_seconds,
                      psm_comparison_start_to_exit=comparison_seconds)
        result = {name: score(gold, output / filename) for name, filename in (
            ("runtime", "img_pred.jsonl"), ("psm6", "psm6.jsonl"), ("psm3", "psm3.jsonl"))}
        recognition = json.loads((output / "recognition.json").read_text())
        by_family = {}
        for arm, records in recognition.items():
            totals = defaultdict(lambda: {"characters": 0, "mapped_characters": 0,
                                          "predictions": 0, "pages": 0})
            for row in records:
                family = gold[row["id"], row["page"]]["family"]
                for key in ("characters", "mapped_characters", "predictions"):
                    totals[family][key] += row[key]
                totals[family]["pages"] += 1
            by_family[arm] = dict(totals)
        identity = subprocess.check_output(["docker", "--context", context, "image", "inspect",
                                             image, "--format", "{{.Id}}"], text=True).strip()
        assert (output / "text_pred.jsonl").stat().st_size == 0
        return {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "container_image": image, "container_id": identity,
                "CPU_quota": workers, "network": "none", "gold_size": len(gold),
                "gold_entities": sum(len(row["gold"]) for row in gold.values()),
                "geometry": "visible-ink boxes, analytic rotated boxes and rasterized native PDF text",
                "comparison": "PSM3/6 direct hOCR, same detector and projector; production includes its routing, reread and PDF text-layer",
                "seconds": timing, "scores": result, "recognition": by_family}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="practicum-cpu:cpu90-04")
    parser.add_argument("--context", default="default")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--inside", action="store_true")
    args = parser.parse_args()
    if args.inside:
        _inside(Path("/data/input"), Path("/data/output"))
    else:
        report = run(args.image, args.context, args.workers)
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        args.report.write_text(payload, encoding="utf-8")
        print(payload, end="")


if __name__ == "__main__":
    main()
