"""Conservative document fields for vehicle records."""

import re

FLAGS = re.I
BOUND_L = r"(?<![\w/])"
BOUND_R = r"(?![\w/])"
PTS_LABEL = (
    r"\b(?:(?:серия\s+и\s+)?номер\s+|реквизит\w*\s+)?(?:[эе]птс|птс|паспорт\w*\s+(?:транспортн\w*\s+средств\w*|автомобил\w*|ТС)|"
    r"vehicle\s+(?:passport|title)|electronic\s+vehicle\s+(?:passport|title))(?:\s+(?:number|reference|document))?\b"
)
OSAGO_LABEL = (
    r"\b(?:(?:номер|реквизит\w*)\s+)?(?:полис\w*\s+)?(?:осаго|osago|(?:полис\w*|договор\w*)\s+(?:обязательн\w*\s+)?автострахован\w*|"
    r"(?:compulsory\s+)?motor\s+(?:liability|insurance)(?:\s+insurance)?\s+policy|"
    r"страхов\w*\s+полис\w*|полис\w*\s+страхован\w*|insurance\s+policy|номер\s+полиса|полис)\b"
)
RU_LIC = (
    r"(?:ву|водительск\w*\s+удостоверени\w*|удостоверени\w*\s+водител\w*|"
    r"водительск\w*\s+прав\w*|прав\w*|документ\w*\s+на\s+право\s+(?:вождени\w*|управлени\w*\s+автомобил\w*))"
)
EN_LIC = r"(?:(?:driver['’]?s?\s+|driving\s+)?licen[cs]e(?:\s+document)?|driving\s+permit)"
SERIES_LABEL = rf"\b(?:сер(?:ия|ии|ию|ией|ийно\w*\s+обозначени\w*)\s+{RU_LIC}|{RU_LIC}\s+серия|{EN_LIC}\s+series|series\s+of\s+{EN_LIC})\b"
NUMBER_LABEL = rf"\b(?:номер\w*\s+{RU_LIC}|{RU_LIC}\s+номер|{EN_LIC}\s+(?:document\s+)?number|number\s+of\s+{EN_LIC})\b"
LIC_LABEL = rf"\b(?:{RU_LIC}|{EN_LIC})\b"
LABELS = {
    k: re.compile(v, FLAGS)
    for k, v in [
        ("ПТС", PTS_LABEL),
        ("ОСАГО", OSAGO_LABEL),
        ("ВУ_СЕРИЯ", SERIES_LABEL),
        ("ВУ_НОМЕР", NUMBER_LABEL),
    ]
}
OTHER_LABEL = re.compile(
    r"\b(?:инн|огрн|vin(?:[- ]код)?|штрихкод|артикул|квитанци\w*|накладн\w*|"
    r"номер\s+(?:заказа|заявки|чека|сч[её]та|транзакции|карты|паспорта\b(?!\s+автомобил))|"
    r"банковск\w*\s+карт\w*|плат[её]жн\w*\s+карт\w*|(?:оплат\w*|оплачен\w*)\s+карт\w*|код\s+подразделения|"
    r"tracking(?:\s+code)?|barcode|item\s+code|order\s+(?:number|id)|"
    r"account\s+number|receipt\s+number|card\s+(?:number|PAN|payment)|payment\s+by\s+card|tax\s+(?:id|number)|"
    r"(?<!vehicle )passport\s+number|registration\s+plate)\b",
    FLAGS,
)

# The gap may contain field wrappers and ordinary sentence verbs, but cannot
# cross another identifier or clause. Direction-specific syntax avoids using a
# caption for a neighbouring field.
LEFT_GAP = re.compile(r"^[^\d;!?|\n.:]{0,40}(?:[:=—–,][^\d;!?|\n.:]{0,30})?$", FLAGS)
RIGHT_GAP = re.compile(
    r"^[\s»”\"'\]}]*(?:[-—–,:]?\s*(?:\(|\[|«|\"))?\s*(?:(?:в\s+(?:поле|строке|позиции|графе)(?:\s+«)?|под\s+обозначением|"
    r"по\s+(?:полю|реквизиту)|(?:under|for|as|in\s+(?:the\s+)?field|in\s+(?:the\s+)?section)\s+)|"
    r"(?:это|так\s+записан(?:о)?|указан(?:о)?|is|was\s+entered\s+as)\s+)*[\s(«\"']*$",
    FLAGS,
)
PATTERNS = [
    ("ПТС", "pts_paper", r"\d{2}[ \t]*[A-ZА-ЯЁ]{2}[ \t]*(?:№[ \t]*)?\d{6}"),
    ("ПТС", "pts_electronic", r"\d{15}"),
    ("ОСАГО", "osago_separated", r"[A-ZА-ЯЁ]{3}(?:[ \t]*[-–—№][ \t]*|[ \t]+)\d{10}"),
    ("ОСАГО", "osago_compact", r"[A-ZА-ЯЁ]{3}\d{10}"),
    ("ВУ_СЕРИЯ", "licence_series_numeric", r"\d{2}[ \t]*\d{2}"),
    ("ВУ_СЕРИЯ", "licence_series_letters", r"\d{2}[ \t]*[A-ZА-ЯЁ]{2}"),
    ("ВУ_НОМЕР", "licence_number", r"\d{6}"),
]
PATTERNS = [
    (label, sub, re.compile(BOUND_L + pattern + BOUND_R)) for label, sub, pattern in PATTERNS
]
COMBINED = re.compile(
    BOUND_L
    + r"(?P<series>\d{2}[ \t]*(?:\d{2}|[A-ZА-ЯЁ]{2}))[ \t]*(?:№[ \t]*)?(?P<number>\d{6})"
    + BOUND_R
)
LICENCE = re.compile(LIC_LABEL, FLAGS)


def _near(text, start, end, label_re):
    left_start = max(0, start - 100)
    right_end = min(len(text), end + 100)
    candidates = []
    for hit in label_re.finditer(text, left_start, start):
        gap = text[hit.end() : start]
        if LEFT_GAP.fullmatch(gap) and not OTHER_LABEL.search(gap):
            candidates.append((len(gap), "left"))
    for hit in label_re.finditer(text, end, right_end):
        gap = text[end : hit.start()]
        if RIGHT_GAP.fullmatch(gap):
            candidates.append((len(gap), "right"))
    return min(candidates, default=None)


def _supported(text, start, end, label):
    hit = _near(text, start, end, LABELS[label])
    if hit is None:
        return False
    rival = _near(text, start, end, OTHER_LABEL)
    if rival is not None and rival[0] <= hit[0]:
        return False
    for other, pattern in LABELS.items():
        if other == label:
            continue
        rival = _near(text, start, end, pattern)
        if rival is not None and rival[0] < hit[0]:
            return False
    return True


def extend(text, predictions, trace=None):
    result = set(predictions)
    accepted = []

    for label, subtype, pattern in PATTERNS:
        for hit in pattern.finditer(text):
            start, end = hit.span()
            if _supported(text, start, end, label):
                accepted.append(((start, end, label), subtype))

    for hit in COMBINED.finditer(text):
        start, end = hit.span()
        if _near(text, start, end, LICENCE) is None:
            continue
        if _near(text, start, end, LABELS["ПТС"]) or _near(text, start, end, OTHER_LABEL):
            continue
        for group, label in [("series", "ВУ_СЕРИЯ"), ("number", "ВУ_НОМЕР")]:
            a, b = hit.span(group)
            accepted.append(((a, b, label), "licence_combined_" + group))

    for span, subtype in accepted:
        a, b, label = span
        if span in result:
            continue
        overlaps = {s for s in result if s[0] < b and s[1] > a}
        if overlaps:
            # A matched policy caption and three-letter prefix identify the
            # full document instead of an enclosed INN or truncated policy.
            if label != "ОСАГО" or any(
                s[2] not in {"ИНН_ЮЛ", "ОСАГО"} or s[0] < a or s[1] != b for s in overlaps
            ):
                continue
            result.difference_update(overlaps)
        result.add(span)
        if trace is not None:
            trace[span] = subtype
    return result
