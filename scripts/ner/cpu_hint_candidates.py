"""Offline typed candidates for the CPU verifier. Spans index the source text."""
from collections import defaultdict
from functools import lru_cache
import re

from corpus import LABELS
from rule_hints import FIELD_INDEX, NEGATIVE_FIELD, detect_evidence

SETTLEMENT = re.compile(
    r"(?<!\w)(?i:пос[её]лок городского типа|п\s*\.\s*г\s*\.\s*т\s*\.|пгт|"
    r"пос[её]лок|пос\.|село|с\.|деревня|дер\.|д\.|станица|ст-ца)"
    r"[ \t]+[А-ЯЁ][А-Яа-яЁё-]+(?:[ \t]+[А-ЯЁ][А-Яа-яЁё-]+){0,2}"
)
BIRTH = re.compile(r"(?:мест[ое]\s+рождения|родил\w*|появлен\w*\s+на\s+свет)", re.IGNORECASE)
ADDRESS = re.compile(r"(?:адрес|доставк\w*|прожива\w*|город\s*[:=])", re.IGNORECASE)
RUSSIAN_WORD = re.compile(r"(?<!\w)[А-ЯЁ][а-яё]{1,}(?:-[А-ЯЁ]?[а-яё]{2,})?(?!\w)")
QUOTES = {("«","»"), ("“","”"), ('"','"'), ("‘","’")}
TAGS = {"Surn": "ФАМИЛИЯ", "Name": "ИМЯ", "Patr": "ОТЧЕСТВО"}


FIELD_LABELS = {alias: LABELS[index] for key, index in FIELD_INDEX.items()
                for alias in (key, key.replace("о", "0").replace("e", "3"))}
FIELD_KEY = "|".join(map(re.escape, sorted(FIELD_LABELS, key=len, reverse=True)))
REVERSE_FIELD = re.compile(
    r"[ \t]+(?P<negated>не[ \t]+)?"
    r"(?:указан[аоы]?|записан[аоы]?|внес[её]н[аоы]?|привед[её]н[аоы]?|стоит)"
    r"[ \t]+в[ \t]+(?:графе|поле|строке)[ \t]+"
    r'(?:«(?P<angled>' + FIELD_KEY + r')»|"(?P<plain>' + FIELD_KEY + r')")',
    re.IGNORECASE,
)
FORWARD_FIELD = re.compile(
    r"\bthe[ \t]+(?P<key>" + FIELD_KEY + r")[ \t]+(?:entry|field)"
    r"[ \t]+(?:reads|contains|shows|lists)\b[ \t]*", re.IGNORECASE,
)
OCR_KEYS = "|".join(map(re.escape, sorted(FIELD_LABELS.keys() - FIELD_INDEX.keys(),
                                         key=len, reverse=True)))
OCR_QUOTED_FIELD = re.compile(
    r"(?<!\w)(?P<key>" + OCR_KEYS + r")\b[ \t]*(?:[:=→—])[ \t]*"
    r'(?P<value>«[^»\r\n]+»|“[^”\r\n]+”|"[^"\r\n]+")',
    re.IGNORECASE,
)
CLAUSE_END = re.compile(
    r"[!?;|\r\n]|(?<!\bд)(?<!\bкв)(?<!\bкорп)(?<!\bул)(?<!\bруб)"
    r"(?<!\bстр)(?<!\bapt)(?<!\bst)(?<!\bmr)(?<!\bms)\.(?=\s|$)",
    re.IGNORECASE,
)
EMPTY_VALUE = re.compile(r"(?:нет|пусто|отсутствует|n/a|none|null|[-—]+)", re.IGNORECASE)
FIELD_FORMATS = {
    "ДАТА_РОЖДЕНИЯ": re.compile(r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}([./])\d{1,2}\1\d{4})(?![\d./-])"),
    "ЗАРПЛАТА": re.compile(
        r"(?:[$€£][ \t]*\d+(?:[, .\u00a0]\d{3})*(?:[.,]\d{2})?|"
        r"\d+(?:[ ,.\u00a0]\d{3})*(?:[.,]\d{2})?[ \t]*(?:₽|руб\.?|USD\b|EUR\b|RUB\b))",
        re.IGNORECASE,
    ),
    "ДОМ_КВАРТИРА": re.compile(
        r"(?:д(?:ом)?\.?[ \t]*\d+[а-яa-z]?(?:/\d+)?"
        r"(?:,[ \t]*(?:корп(?:ус)?|стр(?:оение)?|кв(?:артира)?)\.?[ \t]*\d+[а-яa-z]?)*|"
        r"\d+[a-z]?(?:,[ \t]*(?:unit|apt\.?)\s*\d+[a-z]?))\b", re.IGNORECASE,
    ),
}


def field_span(text, start, end, kind):
    value = text[start:end]
    start += len(value) - len(value.lstrip(" \t\r\n📄"))
    end -= len(value) - len(value.rstrip())
    evidence = set()
    if end - start > 2 and (text[start], text[end - 1]) in QUOTES:
        start, end = start + 1, end - 1
        evidence.add("boundary.paired_quotes")
    pattern = FIELD_FORMATS.get(kind)
    match = pattern.match(text, start, end) if pattern and start < end else None
    if match and match.end() < end and text[match.end()] in " \t(,":
        end = match.end()
        evidence.add("boundary.field_format")
    return start, end, evidence


def contextual_fields(text):
    boundaries = [match.span() for match in CLAUSE_END.finditer(text)]
    boundary_index = 0
    left = 0
    for match in REVERSE_FIELD.finditer(text):
        while boundary_index < len(boundaries) and boundaries[boundary_index][1] <= match.start():
            left = max(left, boundaries[boundary_index][1])
            boundary_index += 1
        if not match["negated"]:
            yield left, match.start(), match["angled"] or match["plain"], "field.context.reverse"
        left = match.end()
    for match in FORWARD_FIELD.finditer(text):
        boundary = CLAUSE_END.search(text, match.end())
        yield match.end(), boundary.start() if boundary else len(text), match["key"], "field.context.forward"
    for match in OCR_QUOTED_FIELD.finditer(text):
        yield *match.span("value"), match["key"], "field.context.ocr"


def morphology():
    """Load only when the user enables dictionary candidates."""
    import pymorphy3

    analyzer = pymorphy3.MorphAnalyzer()

    @lru_cache(maxsize=32768)
    def tags(token):
        return tuple(sorted({label for form in analyzer.parse(token) if form.is_known
                             for tag,label in TAGS.items() if tag in form.tag}))

    return tags


def collect(text, morph_tags=None, *, contextual=True):
    output = defaultdict(set)
    for candidate in detect_evidence(text):
        start,end = candidate.start,candidate.end
        evidence = {candidate.source, *candidate.evidence}
        if candidate.source == "field.alias":
            if contextual:
                start, end, boundary_evidence = field_span(text, start, end, candidate.type)
                evidence.update(boundary_evidence)
            elif end - start > 2 and (text[start], text[end - 1]) in QUOTES:
                start, end = start + 1, end - 1
                evidence.add("boundary.paired_quotes")
        output[start,end,candidate.type].update(evidence)
    if contextual:
        for start, end, key, source in contextual_fields(text):
            kind = FIELD_LABELS[key.casefold()]
            start, end, evidence = field_span(text, start, end, kind)
            value = text[start:end]
            if value and not (EMPTY_VALUE.fullmatch(value) or NEGATIVE_FIELD.search(value)):
                output[start, end, kind].update({source, "field_anchor", *evidence})
    for match in SETTLEMENT.finditer(text):
        start,end=match.span()
        before=text[max(0,start-72):start]
        kind="МЕСТО_РОЖДЕНИЯ" if BIRTH.search(before) else "ГОРОД" if ADDRESS.search(before) else "МЕСТОПОЛОЖЕНИЕ"
        output[start,end,kind].add("settlement.marker")
    if morph_tags is not None:
        for match in RUSSIAN_WORD.finditer(text):
            for kind in morph_tags(match[0]):
                output[match.start(),match.end(),kind].add("morph.dictionary")
    return dict(output)
