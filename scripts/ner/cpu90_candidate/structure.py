"""Conservative field matching. All coordinates index the untouched input."""

import json
import re
from ipaddress import ip_address
from pathlib import Path


def normalize(key):
    return " ".join(key.casefold().replace("ё", "е").replace("_", " ").split())


aliases = {}
for row in Path(__file__).with_name("fields.txt").read_text().splitlines():
    kind, *names = row.split("|")
    for name in names:
        if aliases.setdefault(normalize(name), kind) != kind:
            raise ValueError(f"Conflicting field alias {name!r}")

patterns = {
    "КАРТА_CVV": r"\d{3,4}",
    "КАРТА_PIN": r"\d{4}",
    "КАРТА_СРОК": r"(?:0[1-9]|1[012])[./-](?:20)?\d\d",
    "КАРТА_PAN": r"(?:\d[ \u00a0-]?){12,18}\d",
    "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": r"\d{3}[- ]?\d{3}",
    "ПАСПОРТ_СЕРИЯ": r"\d\d ?\d\d",
    "ВУ_СЕРИЯ": r"\d\d ?[А-Я0-9]{2}",
    "EMAIL": r"[^\s@]+@[^\s@]+\.\w+",
    "URL": r"https?://\S+",
    "ТОКЕН": r"[\w.+/=-]{12,}",
    "ПАРОЛЬ": r"(?=.*\d)\S{6,}",
    "ЛОГИН": r"[\w.@+-]{3,}",
    "COOKIE": r"[\w.-]+=[\w.+/=-]{8,}",
    "ТЕЛЕФОН": r"\+?[\d() -]{9,24}",
    "MAC": r"(?:[\da-f]{2}[:-]){5}[\da-f]{2}",
    "SWIFT": r"[a-z]{6}\w{2}(?:\w{3})?",
    "VIN": r"[a-hj-npr-z0-9]{17}",
    "IBAN": r"[A-Z]{2}\d\d[ \u00a0A-Z0-9]{11,38}",
    "ЭСП": r"[\d -]{10,22}",
    "СНИЛС": r"\d{3}-?\d{3}-?\d{3}[ \u00a0-]?\d\d",
    "ДАТА_РОЖДЕНИЯ": r"\d{1,4}[-./]\d\d[-./]\d{2,4}|\d{1,2} [а-я]+ \d{4}(?: года)?",
    "ЗАРПЛАТА": r"\d[\d \u00a0,.]*[^\d]*",
    "ПТС": r"\d{15}|\d\d ?[А-Я]{2} ?\d{6}",
    "ОСАГО": r"[А-Я]{3}[ №-]*\d{10}",
    "ГОСНОМЕР": r"[А-Я]\d{3}[А-Я]{2} ?\d{2,3}",
    "ГЕОЛОКАЦИЯ": r"[+-]?\d{1,3}\.\d+[ NSEW,;+-]+\d{1,3}\.\d+[ NSEW]*",
    "ДОМ_КВАРТИРА": r"(?=.*\d)[\w., /-]+",
}
for kind, n in dict(
    ИНДЕКС=6,
    ПАСПОРТ_НОМЕР=6,
    ВУ_НОМЕР=6,
    ИНН_ФЛ=12,
    ИНН_ЮЛ=10,
    БИК=9,
    ОГРН=13,
    СЧЕТ=20,
    РАСЧЕТНЫЙ_СЧЕТ=20,
    КОРР_СЧЕТ=20,
).items():
    patterns[kind] = rf"\d{{{n}}}"
for kind in ("ИМЯ", "ОТЧЕСТВО", "ФАМИЛИЯ"):
    patterns[kind] = r"[^\W\d_]{2,}(?:-[^\W\d_]+)?"


def valid(k, v):
    if not 1 <= len(v) <= 180 or normalize(v) in {
        "none",
        "null",
        "нет",
        "masked",
        "redacted",
        "удалено",
        "скрыто",
        "не указан",
        "не указано",
        "неизвестно",
        "n/a",
        "true",
        "false",
    }:
        return False
    if k == "IP":
        try:
            ip_address(v)
            return True
        except ValueError:
            return False
    return bool(re.fullmatch(patterns.get(k, r'(?=.*[^\W\d_])[\w «»".,()/–-]{2,120}'), v, re.I))


def csv_cells(line, sep):
    cells = []
    i = 0
    while True:
        if line.startswith('"', i):
            m = re.compile(r'"((?:[^"]|"")*)"').match(line, i)
            if not m:
                return []
            cells.append(m.span(1))
            i = m.end()
        else:
            end = line.find(sep, i)
            end = len(line) if end < 0 else end
            if '"' in line[i:end]:
                return []
            cells.append((i, end))
            i = end
        if i == len(line):
            return cells
        if line[i] != sep:
            return []
        i += 1


def parse(text):
    lines = [(m.start(), m.group()) for m in re.finditer(r"[^\r\n]+", text) if m.group().strip()]
    if text.lstrip().startswith("{"):
        try:
            pairs = json.loads(text, object_pairs_hook=list)
        except (ValueError, RecursionError):
            return "invalid", []
        # Only flat objects. Never search for decoded values in the source.
        if any(isinstance(v, list) for k, v in pairs) or len(
            {normalize(k) for k, v in pairs}
        ) != len(pairs):
            return "invalid", []
        fields = []
        for m in re.finditer(
            r'"((?:[^"\\]|\\.)*)"\s*:\s*(?:"((?:[^"\\]|\\.)*)"|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|null|true|false))',
            text,
        ):
            if "\\" not in m[0]:
                fields.append((m[1], *m.span(2 if m[2] is not None else 3)))
        return "json", fields
    if re.search(
        r"(?im)^(?:Входящее:|Мой ответ:|Собеседник|Ответ:|Абонент:|Reply:|Q[.:]|A[.:]|— )|\?[^\n]*\n",
        text,
    ):
        return "dialogue", []
    for sep, fmt in [("\t", "tsv"), (";", "csv;"), (",", "csv,")]:
        for idx, (_, line) in enumerate(lines[:3]):
            if sep not in line or idx + 1 >= len(lines):
                continue
            keys = [normalize(line[a:b]) for a, b in csv_cells(line, sep)]
            if len(keys) < 2 or len(set(keys)) != len(keys) or "" in keys:
                continue
            fields = []
            for pos, row in lines[idx + 1 :]:
                cells = csv_cells(row, sep)
                if len(cells) != len(keys):
                    break
                fields.extend((key, pos + a, pos + b) for key, (a, b) in zip(keys, cells))
            else:
                return fmt, fields
    for fmt, pattern, rev in [
        ("xml", r'<поле имя="([^"\n]+)">([^<&\r\n]+)</поле>', False),
        ("xml", r'<field name="([^"\n]+)">([^<&\r\n]+)</field>', False),
        ("xml", r"<([\w-]+)>([^<&\r\n]+)</\1>", False),
        ("brackets", r"^([^\[\r\n]+?) +\[([^\]\r\n]+)\]\r?$", False),
        ("reverse", r"^\[([^\]\r\n]+)\] +\(([^\r\n]+)\)\r?$", True),
        ("bullet", r"^• +([^\r\n]+?) +— +([^\r\n]+)", True),
        ("quotes", r"«([^«»\r\n]+)»: «((?:[^«»\r\n]|«[^«»\r\n]*»)*)»(?!:)", False),
        ("equals", r"(?:^|[:|] +)([^:=|\r\n]+)=([^|\r\n]+)", False),
        ("form", r"^([^:\r\n]+): +([^\r\n]+)", False),
    ]:
        fields = [
            (m[2 if rev else 1], *m.span(1 if rev else 2)) for m in re.finditer(pattern, text, re.M)
        ]
        if fields:
            return fmt, fields
    return "other", []


def candidates(text):
    fmt, fields = parse(text)
    result = set()
    passport = any(aliases.get(normalize(key)) == "ПАСПОРТ_НОМЕР" for key, _, _ in fields)
    for key, a, b in fields:
        k = aliases.get(normalize(key))
        if passport and normalize(key) in {"серия документа", "document series"}:
            k = "ПАСПОРТ_СЕРИЯ"
        if normalize(key) == "родился":
            k = "ДАТА_РОЖДЕНИЯ"
        if not k:
            continue
        a += len(text[a:b]) - len(text[a:b].lstrip())
        b = a + len(text[a:b].rstrip())
        if valid(k, text[a:b]):
            result.add((a, b, k))
    return fmt, result
