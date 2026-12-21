"""Conservative reattachment of explicitly separated values. No corpus dependencies."""

import re
from .structure import parse, valid, normalize, aliases
from .literals import extra, combine

RULES = [
    ("ПАРОЛЬ", r"парол\w*|password|passphrase"),
    ("ЛОГИН", r"логин\w*|login|username|имя (?:для входа|пользователя)"),
    ("ТОКЕН", r"токен\w*|token|api key"),
    ("COOKIE", r"cookie|cookies|куки"),
    (
        "ВУ_СЕРИЯ",
        r"(?=.*\b(?:ву|прав|водительск\w*|licen[cs]e|driver)\b).*\b(?:сери\w*|series)",
    ),
    (
        "ВУ_НОМЕР",
        r"(?=.*\b(?:ву|прав|водительск\w*|licen[cs]e|driver)\b).*\b(?:номер\w*|number)",
    ),
    ("ПАСПОРТ_СЕРИЯ", r"(?=.*\b(?:паспорт\w*|passport)\b).*\b(?:сери\w*|series)"),
    ("ПАСПОРТ_НОМЕР", r"(?=.*\b(?:паспорт\w*|passport)\b).*\b(?:номер\w*|number|no)"),
    (
        "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ",
        r"код подразделения|(?:division|department|subdivision) code",
    ),
    (
        "ПАСПОРТ_КЕМ_ВЫДАН",
        r"(?=.*\b(?:паспорт\w*|passport)\b).*\b(?:выдачи|выдан|issuing|issuer)",
    ),
    ("КАРТА_PIN", r"пин(?: код)?|pin"),
    ("КАРТА_CVV", r"cvv2?|cvc2?"),
    ("SWIFT", r"swift"),
    ("ЭСП", r"эсп|кошельк\w*|wallet"),
    ("ИНДЕКС", r"почтов\w+ индекс|zip code|postal code|postcode"),
    ("СТРАНА", r"стран[аыуе]|country|citizenship|государство"),
    ("ДАТА_РОЖДЕНИЯ", r"дата рождения|date of birth|birth date|dob"),
    ("ФАМИЛИЯ", r"фамили[яию]|surname|family name|last name"),
    ("ОТЧЕСТВО", r"отчество|patronymic"),
    ("ДОЛЖНОСТЬ", r"должност[ьи]|job title"),
    ("УЛИЦА", r"улиц[аыуе]|street"),
    ("ГОРОД", r"город|city"),
    ("EMAIL", r"email|e mail|электронн\w+ почт\w*"),
    ("ТЕЛЕФОН", r"телефон\w*|phone|mobile"),
]
TESTS = [(k, re.compile(r"\b(?:" + rx + r")\b")) for k, rx in RULES]
FORBID = re.compile(
    r"\b(?:не|нет|без|no|not|test|образец|пример|sample|hash|хеш|хэш|repeat|confirmation|подтверждение|masked|mask|тип|type|format|формат|длина|length|status|статус|проверка|error|ошибка|policy|политика|reset|сброс|попытки|attempts|count|expired|expiry|date|дата|client id)\b"
)


def field(key):
    key = normalize(key)
    if key in aliases:
        return aliases[key]
    key = re.sub(r"[^\w]+", " ", key).strip()
    if not key or len(key) > 68 or FORBID.search(key):
        return None
    choices = {k for k, rx in TESTS if rx.search(key)}
    return choices.pop() if len(choices) == 1 else None


QUOTED = re.compile(
    r"""(?<!\w)["'«“]([^"»”'\n\\]{1,68})['"»”][ \t]*(?:(?:=>|:|=|→)[ \t]*|(?:(?:стоит|записано|внесено|указано|reads|contains|is)[ \t]+))["'«“]([^"»”'\r\n\\]{1,180})["'»”]"""
)
QA = re.compile(
    r'(?m)^[^?\r\n]{0,88}?[«“"]([^»”"\n]{1,68})[»”"]\s*\?[ \t]*\r?\n[\w ]{1,32}[—–:][ \t]*([^\r\n]{1,180})\r?$'
)
SLOT = re.compile(
    r"(?m)^[ \t]*(?:\[|│[ \t]*|\|[ \t]*)([^\]\n\r│|]{1,68})(?:\][ \t]+|│[ \t]*|\|[ \t]*)([^│|\n\r]{1,180})[│|]?[ \t]*\r?$"
)
KEYVALUE = re.compile(
    r"(?m)^[ \t]*([\w ./()-]{1,68})[ \t]*(?:→|=>|:[ \t]+)([^\r\n]{1,180})\r?$"
)


def pairs(text):
    # Do not parse a damaged JSON object as a mixture of quoted keys.
    if text.lstrip().startswith("{") and parse(text)[0] == "invalid":
        return
    if not any(
        t in text
        for t in (":", "→", "\t", "|", "=", "«", "“", "[", ";", "│", "INSERT", "insert")
    ):
        return
    yield from extra(text)
    for pat in [QUOTED, QA, SLOT, KEYVALUE]:
        for m in pat.finditer(text):
            yield m[1], *m.span(2)
    if "\t" in text or ";" in text or "," in text:
        fmt, cells = parse(text)
        if fmt in ("tsv", "csv;", "csv,"):
            keys = {field(key) for key, _, _ in cells} - {None}
            if len(keys) >= 2:
                yield from cells
            elif fmt == "tsv":
                rows = list(
                    re.finditer(r"(?m)^([^\t\r\n]{1,68})\t([^\t\r\n]{1,180})\r?$", text)
                )
                if len({field(m[1]) for m in rows} - {None}) >= 2:
                    for m in rows:
                        yield m[1], *m.span(2)
    header = None
    last = 0
    for m in re.finditer(r"(?m)^[^\n\r|]{1,80}\|[^\n\r]{1,900}\r?$", text):
        if text[last : m.start()] not in ("\n", "\r\n"):
            header = None
        last = m.end()
        cells = [(v.start(), v.end()) for v in re.finditer("[^|]+", m[0])]
        values = [m[0][i:j].strip() for i, j in cells]
        if len(values) != m[0].count("|") + 1:
            header = None
            continue
        if all(re.fullmatch("[:-]+", t) for t in values):
            continue
        if header and len(header) == len(cells) and not any(field(t) for t in values):
            for name, (i, j) in zip(header, cells):
                yield name, m.start() + i, m.start() + j
        else:
            header = values if sum(bool(field(t)) for t in values) >= 2 else None


def apply(text, base):
    """Preserve existing predictions and fill only uncovered intervals."""
    fields = set()
    for key, a, b in pairs(text):
        a += len(text[a:b]) - len(text[a:b].lstrip())
        b = a + len(text[a:b].rstrip())
        if a >= b:
            continue
        value = text[a:b]
        k = field(key)
        if not k or not valid(k, value) or field(value):
            continue
        if k in ("ПАРОЛЬ", "ТОКЕН", "ЛОГИН", "COOKIE") and (
            value.isdigit()
            or value.casefold()
            in {
                "unknown",
                "true",
                "false",
                "system",
                "error",
                "default",
                "anonymous",
                "root",
            }
        ):
            continue
        if k in ("ПАРОЛЬ", "ТОКЕН") and not (
            any(ch.isdigit() for ch in value) and any(ch.isalpha() for ch in value)
        ):
            continue
        if (
            k
            in (
                "УЛИЦА",
                "ГОРОД",
                "СТРАНА",
                "МЕСТО_РОЖДЕНИЯ",
                "ПАСПОРТ_КЕМ_ВЫДАН",
                "ИМЯ",
                "ОТЧЕСТВО",
                "ФАМИЛИЯ",
            )
            and not value[0].isupper()
        ):
            continue
        if any(c in value for c in ("\t", "\n", ";", ": ", " → ", " | ")):
            continue
        fields.add((a, b, k))
    return combine(base, fields)
