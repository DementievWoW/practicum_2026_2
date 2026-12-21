"""Conservative post-filter over exact candidate spans, with no text edits or document IDs."""

import re
from functools import lru_cache


def words(block):
    return frozenset(block.casefold().split())


CODE = words("""
    inference infer predict prediction forward backward train eval fit transform
    input output return yield await async lambda class def function import from as
    assert raise try except finally with break continue pass while for in if else elif
    match case switch default this self null none false true throw throws catch
    public private static final void new let var const main package namespace
    print range enumerate zip map filter list dict set tuple len str int float bool
    append split join read write open close load dump save run get post put delete
    traceback file line module source args kwargs stdin stdout stderr
""")
ERRORS = words("""
    error exception runtimeerror valueerror typeerror keyerror indexerror attributeerror
    importerror oserror ioerror assertionerror connectionerror timeouterror eoferror
    filenotfounderror permissionerror modulenotfounderror syntaxerror nameerror
    zerodivisionerror overflowerror memoryerror recursionerror unicodeerror
    nullpointerexception illegalargumentexception illegalstateexception runtimeexception
    ioexception classnotfoundexception parseerror validationerror httperror
""")
LEVELS = words("trace debug info warn warning error fatal critical notice alert")
AGENTS = words("""
    mozilla chrome chromium safari firefox edge edg opr opera applewebkit webkit gecko
    mobile android windows linux darwin macintosh okhttp curl wget postmanruntime
""")
STATUS = words("""
    ok created accepted unauthorized forbidden not found bad request timeout conflict
    gone unprocessable internal server error service unavailable gateway method allowed
""")
SERVICES = words("""
    kafka consumer producer broker partition offset lag redis nginx postgres postgresql
    sqlite mysql python java fastapi django flask gunicorn uvicorn http grpc tcp
    docker kubernetes prometheus elasticsearch
""")
VOCAB = CODE | ERRORS | LEVELS | AGENTS | STATUS | SERVICES
LEXICAL = frozenset(
    {
        "ИМЯ",
        "ФАМИЛИЯ",
        "ОТЧЕСТВО",
        "УЛИЦА",
        "ГОРОД",
        "ОРГАНИЗАЦИЯ",
        "МЕСТОПОЛОЖЕНИЕ",
        "МЕСТО_РОЖДЕНИЯ",
        "ДОЛЖНОСТЬ",
    }
)
# Match text around the span on the same line. Never discard arbitrary values in a trace.
TRACE = re.compile(r"^[ \t]*\(most recent call last\)[ \t]*:", re.I)
VERSION = re.compile(r"^[ \t]*(?:/|[ \t])[vV]?(?:\d+\.\d+|\d{8}\b)")
PRODUCT = re.compile(r"\b(?:браузер\w*|browser|user-agent)\s*[:=]?\s*$", re.I)
UA = re.compile(r"^\s*User-Agent\s*:", re.I)
CLIENT = re.compile(
    r"(?:\bclient\s*=\s*[\w.-]{1,24}/|\b(?:версия|version|build)\s*[:=]?\s*)$", re.I
)
NUMVER = re.compile(r"v?\d{1,5}(?:\.\d{1,5}){2,4}", re.I)
TICKET = re.compile(r"\b(?:тикет(?:е|а|у)?|ticket)\s*(?:№|#|:|=)\s*$", re.I)
UUID = re.compile(r"(?<![\da-f-])[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}(?![\da-f-])", re.I)
REQUEST = re.compile(
    r"\b(?:trace[_-]?id|span[_-]?id|request[_-]?id|correlation[_-]?id|идентификатор\s+запроса)\s*[:=]?\s*$",
    re.I,
)
FRAME = re.compile(r'^\s*File\s+["\x27].+?["\x27],\s*line\s+\d+,\s*in\s+$', re.I)
HTTP = re.compile(r"(?:^|\s)(?:HTTP/\d(?:\.\d)?\s+)?([1-5]\d\d)\s+$", re.I)
STMT = re.compile(
    r"^\s*(?:def|async def|return|yield|raise|import|class|await|throw|except|let|const|var|function|from[ \t]+[\w.]+[ \t]+import)\s+"
)
ASSIGN = re.compile(r"^\s*[A-Za-z_]\w*\s*=\s*(?:[\w.]+\s*\(|[\w.]+\s*[-+*/])")
LOG_HEADER = re.compile(r"^\s*(?:\[?[\d:T.,+ /-]{8,40}\]?\s+)?\[?$")
STACK_ROW = re.compile(r"""^\s+["'].*?["'],\s*line\s+\d+""", re.I)
LAG = re.compile(r"\b(?:lag|partition|offset|groupId)\s*[=:]", re.I)
EXPLICIT = re.compile(
    r"""(?:\b(?:фамилия|имя|логин|пароль|user(?:name)?|name|login|password|token|sender|адрес|улица|организация)\b["']?\s*[:=]?\s*["'«]?)$""",
    re.I,
)


@lru_cache(maxsize=1)
def phrases():
    from http import HTTPStatus

    return {str(status.value): status.phrase.casefold() for status in HTTPStatus}


def lexical_reason(before, value, after):
    word = value.casefold()
    if word not in VOCAB or EXPLICIT.search(before):
        return None
    if word == "traceback" and TRACE.match(after):
        return "stack-header"
    if word == "file" and not before.strip() and STACK_ROW.match(after):
        return "stack-file"
    if word in AGENTS and (UA.match(before) or PRODUCT.search(before)) and VERSION.match(after):
        return "browser"
    if word in STATUS:
        m = HTTP.search(before)
        if m:
            phrase = phrases().get(m[1])
            if (
                phrase
                and (word + after).casefold().startswith(phrase)
                and re.match(r"(?:$|[\s.,;:!?\])])", (word + after)[len(phrase) :])
            ):
                return "http-status"
    if word in ("consumer", "producer", "kafka"):
        line = before + value + after
        if re.search(r"\bKafka\s+(?:consumer|producer)\b", line, re.I) and LAG.search(line):
            if (
                word == "kafka"
                and re.match(r"\s+(?:consumer|producer)\b", after, re.I)
                or word != "kafka"
                and re.search(r"\bKafka\s+$", before, re.I)
            ):
                return "kafka-metric"
    if (
        word in LEVELS
        and LOG_HEADER.fullmatch(before)
        and (after.startswith("]") or (before.strip() and after.startswith(" ")))
    ):
        return "log-level"
    if word in ERRORS and not before.strip() and after.startswith(":"):
        return "exception-header"
    if word in SERVICES and re.fullmatch(r"\s*\[(?:INFO|ERROR|WARN|DEBUG)\]\s*", before, re.I):
        if re.match(
            r"[: ]+(?:started|listening|exited|connected|stopped|restarted)\b", after, re.I
        ):
            return "service-log"
    if word in CODE:
        if FRAME.fullmatch(before):
            return "stack-function"
        line = before + value + after
        if (STMT.match(line) or ASSIGN.match(line)) and not re.search(r"""["'#]""", before):
            return "code"
    return None


def structured_reason(text, a, b, label, before, value, after):
    if label in ("IP", "ДАТА_РОЖДЕНИЯ") and CLIENT.search(before) and NUMVER.fullmatch(value):
        # A plain web client suffix can also be the address of a real machine.
        parts = value.split(".")
        if (
            label == "IP"
            and before.endswith("/")
            and len(parts) == 4
            and all(part.isdecimal() and len(part) <= 3 and int(part) <= 255 for part in parts)
        ):
            return None
        return "version"
    if label == "ИНН_ЮЛ" and TICKET.search(before) and value.isdigit() and len(value) != 10:
        return "ticket"
    if label in ("ДАТА_РОЖДЕНИЯ", "ЛОГИН") and b - a <= 36:
        for m in UUID.finditer(text, max(a - 36, 0), min(len(text), b + 37)):
            if (
                m.start() <= a
                and b <= m.end()
                and REQUEST.search(
                    text[max(0, m.start() - 54) : m.start()].rsplit("\n", 1)[-1].rsplit("\r", 1)[-1]
                )
            ):
                return "request-id"
    return None


def rejection(text, span, mode="full"):
    a, b, label = span
    if mode == "global":
        return "word" if text[a:b].casefold() in VOCAB else None
    if label not in LEXICAL and (
        mode != "full" or label not in ("IP", "ДАТА_РОЖДЕНИЯ", "ИНН_ЮЛ", "ЛОГИН")
    ):
        return None
    value = text[a:b]
    if label in LEXICAL and value.casefold() not in VOCAB:
        return None
    before = text[max(0, a - 240) : a].rsplit("\n", 1)[-1].rsplit("\r", 1)[-1]
    after = text[b : b + 100].split("\n", 1)[0].split("\r", 1)[0]
    if label in LEXICAL:
        if mode == "restricted":
            return "word"
        return lexical_reason(before, value, after)
    return structured_reason(text, a, b, label, before, value, after)


def clean(text, spans, mode="full"):
    if mode not in {"global", "restricted", "context", "full"}:
        raise ValueError(mode)
    return {s for s in spans if not rejection(text, s, mode)}
