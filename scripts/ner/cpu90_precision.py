"""Context checks for weak neural additions to explicit V3 evidence."""
import re

import pii_names
import pii_rules
import v6_restore


PERSON = re.compile(r"(?:\bимя|\bзовут|\bимен[ие]м?|\bфио|name|called|dear|уважаем\w*|привет|здравствуй\w*)\b", re.I)
BIRTH = re.compile(r"(?:рожден|роди(?:л|в)|birth|\bdob\b|\bд[./ ]*р\b|\bг[./ ]*р\b)", re.I)
ACCOUNT = re.compile(r"(?:логин|уч[её]тн|аккаунт|пользовател|авторизац|login|user|account|sign.in|username)", re.I)
COUNTRY = re.compile(r"(?:стран|граждан|национальн|адрес|country|nation|citizen|address)", re.I)
MAC = re.compile(r"(?:[a-f0-9]{2}[:-]){5}[a-f0-9]{2}|(?:[a-f0-9]{4}\.){2}[a-f0-9]{4}|[a-f0-9]{12}", re.I)


def plausible(text, span, adjacent, crowded):
    a, b, label = span
    value = text[a:b]
    if label == "ИМЯ":
        return (not crowded or value.lower() in pii_names.FIRST_NAMES or a in adjacent or
                bool(PERSON.search(text[max(0, a-60):a])) or
                bool(re.search(r"(?:^|[ \t]+)[А-ЯЁA-Z]\.?$", value)))
    if label == "MAC":
        return bool(MAC.fullmatch(value))
    if label == "ЛОГИН":
        return bool(ACCOUNT.search(text[max(0, a-64):b+24]))
    if label == "ДАТА_РОЖДЕНИЯ":
        return not crowded or bool(BIRTH.search(text[max(0, a-64):b+32]))
    if label == "СТРАНА":
        return value in pii_rules.COUNTRIES or bool(COUNTRY.search(text[max(0, a-64):b+24]))
    if label == "URL":
        return "." in value or "://" in value
    return True


def refine(text, base, protected):
    extra = base - protected
    adjacent = set()
    for x, y, label in base:
        if label == "ФАМИЛИЯ":
            adjacent.update(range(y, y + 4))
    before = {p for x, y, k in base if k in {"ФАМИЛИЯ", "ОТЧЕСТВО"} for p in range(x-3, x+1)}
    adjacent.update(a for a, b, k in extra if k == "ИМЯ" and b in before)
    # Short single-record examples benefit from implicit person and date evidence.
    # Multiple unaffiliated names or dates in a long log require a local anchor.
    crowded = len(text) > 512 or sum(k in {"ИМЯ", "ДАТА_РОЖДЕНИЯ"} for _, _, k in extra) >= 3
    return protected | {s for s in extra if plausible(text, s, adjacent, crowded)}


def predict(text, engine, verifier, labels):
    protected = v6_restore.rules3(text, list(pii_rules.scan(text)))
    e8, sparse = v6_restore.evidence(text, engine, verifier, labels, protected)
    base = v6_restore.c200.select(protected, e8, sparse, v6_restore.ORIGINAL_THRESHOLDS, "sparse")
    return refine(text, base, protected)
