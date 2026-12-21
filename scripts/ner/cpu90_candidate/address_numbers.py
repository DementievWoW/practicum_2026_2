"""CPU postprocessor working strictly on the original character offsets."""

import re

INDEX, PASSPORT, LICENCE = "ИНДЕКС", "ПАСПОРТ_НОМЕР", "ВУ_НОМЕР"
ROAD, BUILDING, CITY = "УЛИЦА", "ДОМ_КВАРТИРА", "ГОРОД"


def rx(exp):
    return re.compile(exp, re.I)


six = rx(r"(?<![\w+/#.-])\d{6}(?![\w/-]|\.\d)")
anchors = {
    INDEX: rx(r"\b(?:индекс(?:а|у|ом|е)?|(?:zip|postal)[ _-]*(?:code)?|postcode)\b"),
    PASSPORT: rx(r"\b(?:паспорт(?:а|у|ом|е|н(?:ый|ого|ом|ые|ых|ая|ой|ыми))?|passport)\b"),
    LICENCE: rx(
        r"\b(?:водительск\w{1,4}\s+(?:удостоверени\w{1,3}|прав\w{0,3})|удостоверени\w{1,3}\s+водителя|в[ /]?у|driver[’s_ -]{1,4}licen[cs]e)\b"
    ),
}
post = rx(
    r"\b(?:почт\w*|адрес\w*|отправк\w*|посыл\w*|конверт\w*|достав\w*|получател\w*|письм\w*|прописк\w*|отделени\w*|корреспонденц\w*|postal|zip|postcode)\b"
)
denied = rx(
    r"\b(?:код\w*|заказ\w*|плат[её]ж\w*|заяв\w*|талон\w*|сч[её]т\w*|акт\w*|транзакц\w*|протокол\w*|справк\w*|запрос\w*|check|цен\w*|ошиб\w*|запис\w*систем\w*|баз[ыа]|таблиц\w*|масс\w*|идентификатор\w*|сертификат\w*|дела|обращени\w*|sms|смс|otp|pin|трек\w*|отправлени\w*|номерок|договор\w*|накладн\w*|пропуск\w*|карты|полис\w*|птс|транспортн\w*|издели\w*|тамож\w*|устройств\w*|оборудовани\w*|груза|билет\w*|товар\w*|загран\w*|иностранн\w*|request|payment|order|case|ticket|error)\b"
)
number = rx(r"№|#|\b(?:номер\w*|no|number|num)\b")
series = rx(r"(?<!\d)(?:\d{4}|\d{2}[ \-]\d{2})\s*(?:[,;№#:\-]\s*)?$")
document_series = rx(r"\b(?:сери[яюи]|series)\b")
split = rx(r"[;|!\n]|[.](?:\s+|$)")


def normalize(s):
    return s.replace("_", " ").lower().replace("ё", "е")


def propose_number(t, a, b):
    # Search within a compact clause, with a single previous sentence available for coreference.
    left = normalize(t[max(0, a - 122) : a])
    right = normalize(t[b : b + 65])
    if re.search(r"\d\s*[-/]\s*$", left) or re.match(r"\s*[-/]\s*\d", right):
        return None
    if re.search(r"\d\s*[:.]\s*$", left):
        return None
    if re.search(r"[;|]\s*$", left) and left.count(";") + left.count("|") > 1:
        return None
    suffix = re.match(r"^[ \t]*[—–:-][ \t]+([^\n,;.!?]{1,57})", right)
    if suffix and not denied.search(suffix[1]):
        group = [k for k, pat in anchors.items() if pat.search(suffix[1])]
        if len(group) == 1 and (
            post.search(suffix[1]) if group[0] == INDEX else number.search(suffix[1])
        ):
            return group[0]
    matches = [(m.end(), m.start(), k) for k, pat in anchors.items() for m in pat.finditer(left)]
    if not matches:
        return None
    end, start, k = max(matches)
    gap = left[end:]
    if len(gap) > 75 or len(split.findall(gap)) > 1 or re.search(r"\n\s*\n|\|", gap):
        return None
    if re.search(r"""\bvalues\s*\(|["']\s*,\s*["']|\t[^\r\n]*\t""", gap):
        return None
    if "\n" in gap and any(c in gap for c in ("\t", ";", '","')):
        return None
    if denied.search(gap) or re.search(r"\d{5,}", gap):
        return None
    if re.search(r"\b(?:заявк\w*|запрос\w*|анкета|талон|заказ)\s+(?:на|по)\s*$", left[:start]):
        return None
    if k == INDEX:
        if not post.search(left[max(0, start - 75) :]) or re.search(r"\d", gap):
            return None
        if re.search(r"\b(?:номер|показател\w*|пользовател\w*|индексац\w*|инфляц\w*)\b", gap):
            return None
        if len(gap) > 48:
            return None
        return k
    prefix = left[max(0, start - 30) : start]
    if re.search(
        r"\b(?:техническ\w*|кадастров\w*|электронн\w*|заграничн\w*|иностранн\w*)\s*$", prefix
    ):
        return None
    if re.search(r"\d", gap) and not (series.search(gap) or document_series.search(gap)):
        return None
    if document_series.search(gap) and not (number.search(gap) or series.search(gap)):
        return None
    if number.search(gap) or series.search(gap) or (len(gap) < 40 and number.search(prefix)):
        return k
    return None


def add(out, span, expand=False):
    a, b, k = span
    if span in out:
        return
    overlap = {(x, y, z) for x, y, z in out if x < b and y > a}
    if overlap:
        if not expand or not all(a <= x < y <= b and z == k for x, y, z in overlap):
            return
        out.difference_update(overlap)
    out.add(span)


def numbers(t, base):
    out = set(base)
    for m in six.finditer(t):
        k = propose_number(t, *m.span())
        if k:
            add(out, (*m.span(), k))
    return out


# Allow spaces inserted by tokenization. Preserve punctuation inside entity boundaries.
street_mark = r"(?:улиц[аеуы]|вулиц[яі]|переул(?:ок|ке|ка)|проспект[ае]?|шоссе|бульвар[ае]?|проезд[ае]?|набережная|площадь|аллея|тракт|провулок|пр-т|б-р|(?:ул|пер|просп|пр|наб|бул|пл|вул|пров|пр-т|б-р|ш|ал|пр-д)[ \u00a0]*\.|ул|пер|пр|бул|вул)"
name = r"[А-ЯЁІЇЄҐ][А-ЯЁІЇЄҐа-яёіїєґ]{1,32}(?:[’'][А-ЯЁІЇЄҐа-яёіїєґ]{1,24})?(?:-(?:на-)?[А-ЯЁІЇЄҐа-яёіїєґ]{1,26}){0,2}"
proper = rf"(?:\d{{1,2}}-(?:я|й|го)[ \u00a0]+)?{name}(?:[ \u00a0]+{name}){{0,2}}"
roads = re.compile(rf"(?<![\w.-])(?P<mark>(?i:{street_mark}))[ \u00a0]+(?P<name>{proper})(?![\w-])")
building_no = r"(?:№[ \u00a0]*)?\d{1,4}(?:(?:[ \u00a0]*/[ \u00a0]*|-)\d{1,4})?(?:-?[А-Яа-яЁёA-Za-zІі])?(?![\w/-]|\.\d)"
home_prefix = r"(?:дом(?:а|е)?|д[ \u00a0]*\.|будинок|буд[ \u00a0]*\.)[ \u00a0]*"
room_prefix = (
    r"(?:квартира|строение|корпус|офис|помещение|(?:кв|стр|корп|к|оф|пом)[ \u00a0]*\.)[ \u00a0]*"
)
extra = rf"(?:[ \u00a0]*,?[ \u00a0]+(?:{room_prefix}){building_no}){{0,5}}"
building = rx(rf"(?P<unit>(?:{home_prefix})?{building_no}{extra})")
standalone = rx(rf"(?<![\w.]){home_prefix}{building_no}{extra}")
boundary = re.compile(r"[ \u00a0]*(?:[,;][ \u00a0]*|[ \u00a0]+)")
city = re.compile(rf"(?<![\w.])(?i:г[ \u00a0]*\.|город)[ \u00a0]+{name}(?![\w-])")
addr = rx(
    r"\b(?:адрес\w*|прожив\w*|прописк\w*|прописан\w*|достав\w*|почтов\w*|местожительств\w*|улиц\w*|переулок|дом|ул|пер|вул|кв)\b"
)
tail_block = rx(
    r"^[ \u00a0]*(?:год\w*|г[ \u00a0]*\.|руб\w*|₽|%|час\w*|минут\w*|км\b|метр\w*|дня|раз\b|балл\w*|тыс\w*)"
)


def add_address(t, base):
    out = set(base)
    for m in roads.finditer(t):
        start, end = m.span()
        sep = boundary.match(t, end)
        home = building.match(t, sep.end()) if sep else None
        if home and tail_block.match(t[home.end() : home.end() + 18]):
            home = None
        if not home and not addr.search(t[max(0, start - 76) : start] + " " + t[end : end + 60]):
            continue
        if m["mark"].lower() in {"пр", "пер", "бул", "ул"} and not home:
            continue
        add(out, (start, end, ROAD), True)
        if home and (start, end, ROAD) in out:
            add(out, (*home.span(), BUILDING), True)
    # A preceding tagged street also supports unprefixed building numbers.
    for a, b, kind in tuple(out):
        if kind != ROAD or "\t" in t[a:b]:
            continue
        bridge = boundary.match(t, b)
        if not bridge:
            continue
        m = building.match(t, bridge.end())
        if not m or tail_block.match(t[m.end() : m.end() + 18]):
            continue
        if not roads.fullmatch(t[a:b]) and not addr.search(t[max(0, a - 48) : b]):
            continue
        add(out, (*m.span(), BUILDING), True)
    if not any(k == ROAD for a, b, k in out) and not addr.search(t):
        return out
    for m in standalone.finditer(t):
        a, b = m.span()
        if not addr.search(t[max(0, a - 70) : a]) and not any(
            k == ROAD and 0 <= a - y <= 12 for x, y, k in out
        ):
            continue
        if not tail_block.match(t[b : b + 18]):
            add(out, (a, b, BUILDING), True)
    for m in city.finditer(t):
        a, b = m.span()
        if not any(k == ROAD and -6 <= x - b <= 16 for x, y, k in out):
            continue
        if re.search(r"\d[ \u00a0]*$", t[max(a - 6, 0) : a]):
            continue
        add(out, (a, b, CITY), True)
    return out


def apply(t, base):
    return add_address(t, numbers(t, base))
