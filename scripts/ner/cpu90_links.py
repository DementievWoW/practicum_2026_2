"""Bind a complete quoted caption to a nearby answer, without crossing turns."""
import re

import cpu90_context as local
import cpu90_fields as fields
import pii_rules as rules


ALIASES = {
    **local.CAPTIONS,
    "ДАТА_РОЖДЕНИЯ": r"дата рождения|date of birth|dob",
    "КАРТА_PAN": r"номер (?:банковской )?карты|(?:payment |credit |debit )?card number|pan",
    "ЗАРПЛАТА": r"зарплата|оклад|заработная плата|(?:monthly )?salary",
    "ТЕЛЕФОН": r"(?:номер )?телефон[а]?|(?:mobile )?phone(?: number)?",
    "EMAIL": r"(?:электронная )?почта|e-?mail(?: address)?",
    "IP": r"ip(?:-адрес| address)?|client ip",
    "MAC": r"mac(?:-адрес| address)?",
    "URL": r"ссылка|url|web ?(?:site|page|address)",
    "ОРГАНИЗАЦИЯ": r"организация|компания|название организации|company(?: name)?|organi[sz]ation",
    "ТОКЕН": local.CAPTIONS["ТОКЕН"] + r"|ключ api",
}
CAPTION = re.compile("|".join(f"(?P<f{i}>{s})" for i, s in enumerate(ALIASES.values())), re.I)
KINDS = tuple(ALIASES)
SHAPES = {
    "ДАТА_РОЖДЕНИЯ": rules.DATE,
    "КАРТА_PAN": rules.PAN,
    "ЗАРПЛАТА": rules.SALARY,
    "ТЕЛЕФОН": rules.PHONE_RUN,
    "EMAIL": rules.EMAIL,
    "IP": rules.IPV4,
    "MAC": rules.MAC,
    "URL": rules.URL_SCHEME,
    "ОРГАНИЗАЦИЯ": rules.ORG,
}
PAIR = re.compile(r"""(?P<open>["«“\[])(?P<body>[^"»”\]\r\n]{1,140})(?P<close>["»”\]])""")
QUESTION = re.compile(r"""[ \t]*[?.:!—]?[ \t]*\r?\n[ \t]*(?:[-—–]|ответ:|answer:|[Aa]:)[ \t]*""", re.I)
REVERSE = re.compile(
    r"[\s,.:—–=-]{1,8}(?:[\w-]+[ \t]+){0,4}(?:граф[аеуы]|строк[аеуы]|пол[ея]|field|column|as|under)[ \t:]*", re.I)
CLAIM = re.compile(r"\b(?:не|нет|без|not|never|ignore|кроме)\b", re.I)
ABSENT = re.compile(r"(?:не\s|без\s|нет\b|пропуск\b|неизвест|not\s|no\s|omitted|unknown)", re.I)


def identify(s):
    hit = CAPTION.fullmatch(" ".join(s.replace("_", " ").split()))
    return KINDS[hit.lastindex - 1] if hit else None


def valid(text, start, end, kind):
    value = text[start:end]
    if not kind or ABSENT.match(value) or not local.allowed(text, start, end, kind):
        return False
    if kind in SHAPES:
        return bool(SHAPES[kind].fullmatch(value)) and (kind != "IP" or rules.ip_valid(value))
    return local.validated(kind, value)


def linked(text):
    prev = None
    for hit in PAIR.finditer(text):
        if fields.WRAP[hit["open"]] != hit["close"]:
            prev = None
            continue
        kind = identify(hit["body"])
        if kind and not fields.NEGATIVE.search(text[max(0, hit.start() - 24):hit.start()]):
            if prev and hit.start() - prev.end() <= 72:
                gap = text[prev.end():hit.start()]
                if REVERSE.fullmatch(gap) and not CLAIM.search(gap):
                    a, b = prev.span("body")
                    if not identify(prev["body"]) and valid(text, a, b, kind):
                        yield a, b, kind
            turn = QUESTION.match(text, hit.end())
            if turn:
                a = turn.end()
                end = a + len(re.split(r"[\r\n]", text[a:a+145], maxsplit=1)[0].rstrip())
                if end - a <= 140:
                    b = end - int(text[end-1:end] in (".", ";", ","))
                    quoted = PAIR.fullmatch(text, a, b) if a < b else None
                    if quoted and fields.WRAP[quoted["open"]] == quoted["close"]:
                        a, b = quoted.span("body")
                    if a < b and valid(text, a, b, kind):
                        yield a, b, kind
        if prev and hit.start() - prev.end() <= 12:
            gap = text[prev.end():hit.start()]
            if re.fullmatch(r"[ \t]*[:=→][ \t]*", gap):
                key = identify(prev["body"])
                a, b = hit.span("body")
                if key and not fields.NEGATIVE.search(text[max(0, prev.start()-24):prev.start()]) and valid(text, a, b, key):
                    yield a, b, key
        prev = hit


def variants(text, baseline):
    original = local.extend(text, baseline)
    result = set(original)
    for a, b, label in linked(text):
        conflicts = {(x, y, k) for x, y, k in result if x < b and y > a}
        if all(a <= x < y <= b and k in fields.REPLACE.get(label, ()) for x, y, k in conflicts):
            result.difference_update(conflicts)
            result.add((a, b, label))
    return {"v6": baseline, "guarded": original, "linked": result}
