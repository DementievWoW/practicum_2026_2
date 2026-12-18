"""Read PDF word positions in raster pixels, or use OCR on scans."""
import io
import math
import re
import subprocess
from xml.etree import ElementTree

from PIL import Image, ImageDraw

import pii_rules as rules


def text_layer(path, index, width, height, raster=None):
    command = ["pdftotext", "-f", index, "-l", index, "-r", "150",
               "-bbox-layout", "-enc", "UTF-8", str(path), "-"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        return None
    try:
        return parse_layer(result.stdout, width, height, raster)
    except (ElementTree.ParseError, KeyError, ValueError, OverflowError):
        return None


def covers_ink(raster, rectangles):
    """Keep short text layers only if the visible text fits their word regions."""
    with Image.open(io.BytesIO(raster)) as page:
        image = page.convert("L")
    total = sum(image.histogram()[:150])
    if not total:
        return False
    erase = ImageDraw.Draw(image)
    for x, y, r, b in rectangles:
        margin = max(2, round(.35*(b-y)))
        erase.rectangle((x-margin, y-margin, r+margin, b+margin), fill=255)
    return sum(image.histogram()[:150]) <= .03 * total


def parse_layer(raw, width, height, raster=None):
    # Poppler reports page dimensions in points, but word boxes at the requested DPI.
    root = ElementTree.fromstring(raw)
    page = root.find(".//{*}page")
    if page is None:
        return None
    if any(abs(float(page.attrib[key]) * 150 / 72 - pixels) > 2
           for key, pixels in (("width", width), ("height", height))):
        return None
    chunks, boxes, rectangles = [], [], []
    for line in page.iterfind(".//{*}line"):
        sep = "\n"
        for word in line.iterfind("{*}word"):
            value = (word.text or "").strip()
            if not value:
                continue
            x, y, r, b = [float(word.attrib[key]) for key in ("xMin", "yMin", "xMax", "yMax")]
            if not (-2 <= x < r <= width+2 and -2 <= y < b <= height+2):
                return None
            rectangles.append((x, y, r, b))
            if chunks:
                chunks.append(sep)
                boxes.append(None)
            sep = " "
            chunks.append(value)
            step = (r - x) / len(value)
            # Approximate offsets within a word only. Whole words keep Poppler's bounds.
            boxes.extend((math.floor(x+i*step), math.floor(y), math.ceil(x+(i+1)*step), math.ceil(b))
                         for i in range(len(value)))
    text = "".join(chunks)
    if "\ufffd" in text or not text:
        return None
    if sum(c.isalnum() for c in text) < 120 or len(text.splitlines()) < 4:
        if raster is None or len(rectangles) < 2 or not covers_ink(raster, rectangles):
            return None
    return text, boxes


# Text wrapped across physical lines retains one character index per source character.
LEGAL = re.compile(
    r"(?<!\w)(?:(?:публичн\w* |непубличн\w* )?акционерн\w* обществ\w*|"
    r"обществ\w* с ограниченной ответственностью|(?:[ОЗП]?АО|ООО|АНО|ФГУП|НКО))"
    r' *[«"][^»"]{2,110}[»"]', re.I)
FEDERATION = re.compile(r"\bРоссийск(?:ая|ой|ую) Федераци[яию]\b")
HOUSE = re.compile(
    r"(?<!\w)(?:д\.|дом|вл\.) *\d+[а-яa-z]?(?:/\d+)?"
    r"(?:,? *(?:к\.|корп(?:ус)?\.?|стр(?:оение)?\.?|кв(?:артира)?\.?|оф(?:ис)?\.?|"
    r"пом(?:ещение)?\.?|подъезд|этаж|вл(?:адение)?\.?) *\d+[а-яa-z]?(?:/\d+)?){0,5}", re.I)
DISTRICT = re.compile(
    r"(?<!\w)(?:(?:вн\. *тер\. *(?:г\.)?|внутригородская территория города) *)?"
    r"(?:муниципальный округ|городской округ|муниципальный район|район|микрорайон|мкр\.) +"
    r"[А-ЯЁа-яё][А-ЯЁа-яё-]{2,}(?: [А-ЯЁа-яё-]{2,}){0,2}(?= *,|$)", re.I)
POST = re.compile(r"(?<![\w-])\d{6}(?![\w-])")
TOWN = re.compile(r"(?<![\w-])(?:(?:г\.|город) *)?[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?(?= *,)")
ADDRESS = re.compile(r"\b(?:адрес|улица|ул\.|дом |д\. *\d|проспект|переулок|пер\.|набережная)", re.I)
WEB = re.compile(r"(?<![\w.])www\.[\w.-]+\.[a-zа-я]{2,12}(?:/[\w./?=%&-]*)?", re.I)


def additions(text):
    flat = text.replace("\n", " ")
    for pattern, kind in ((LEGAL, "ОРГАНИЗАЦИЯ"), (FEDERATION, "СТРАНА"), (WEB, "URL")):
        for hit in pattern.finditer(flat):
            if kind == "ОРГАНИЗАЦИЯ" and rules.BANK_WORD.search(hit[0]):
                continue
            yield *hit.span(), kind
    for hit in HOUSE.finditer(flat):
        area = flat[max(0, hit.start()-120):hit.end()+100]
        if ADDRESS.search(area) and (POST.search(area) or rules.STREET_FORWARD.search(area)
                                     or rules.STREET_REVERSE.search(area)):
            yield *hit.span(), "ДОМ_КВАРТИРА"
    for hit in POST.finditer(flat):
        a, b = max(0, hit.start()-180), min(len(flat), hit.end()+120)
        if not ADDRESS.search(flat[a:b]):
            continue
        if not (HOUSE.search(flat[a:b]) or rules.STREET_FORWARD.search(flat[a:b])
                or rules.STREET_REVERSE.search(flat[a:b])):
            continue
        yield *hit.span(), "ИНДЕКС"
        for city in TOWN.finditer(flat, a, b):
            if city[0] in rules.CITIES or city[0].startswith(("г.", "город ")):
                yield *city.span(), "ГОРОД"
        for pattern in (DISTRICT, rules.REGION):
            for region in pattern.finditer(flat, a, b):
                yield *region.span(), "МЕСТОПОЛОЖЕНИЕ"


def extend(text, predictions):
    result = set(predictions)
    for a, b, label in additions(text):
        conflicts = {(x, y, k) for x, y, k in result if x < b and y > a}
        if all(a <= x < y <= b and k in {label, "ИМЯ", "ФАМИЛИЯ", "ОРГАНИЗАЦИЯ", "КАРТА_CVV"}
               for x, y, k in conflicts):
            result.difference_update(conflicts)
            result.add((a, b, label))
    return result
