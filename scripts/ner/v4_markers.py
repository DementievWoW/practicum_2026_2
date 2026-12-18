"""Address aliases and conservative contextual checks for V3 candidate scores."""

import re

from pii_rules import CITIES

MARKERS = {
    word: role
    for role, forms in {
        "city": "г гор город",
        "street": "ул улица пр-т проспект пер переулок наб набережная б-р бульвар шоссе",
        "house": "д дом",
        "unit": "кв квартира",
        "part": "корп корпус стр строение пом помещение оф офис",
    }.items()
    for word in forms.split()
}
KNOWN = {city.casefold() for city in CITIES}
WORD = re.compile(r"(?<![\w-])[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*\.?")
SPACE = r"[ \t\u00a0]*"
NUMBER = re.compile(rf"{SPACE}№?{SPACE}\d{{1,4}}[а-яА-ЯёЁ]?(?:/\d+)?(?![\w/]|[.,]\d)")
NAME = re.compile(rf"{SPACE}([А-ЯЁ][а-яёА-ЯЁ-]+(?:[ \t]+[А-ЯЁ][а-яёА-ЯЁ-]+)?)")
YEAR = re.compile(r"\b(?:19|20)\d\d\s*$")
QUARTER = re.compile(r"(?i)\b(?:[1-4]|I{1,3}|IV)\s*$")
CALENDAR = re.compile(r"(?i)\s*(?:год[ау]?|г\.|квартал)\b")
ADDRESS = re.compile(r"(?i)\b(?:адрес|доставка|прописка|регистрация)\b")
SHEETS = re.compile(r"(?i)\bномер[аы]?\s+(?:листов|страниц)\b")
PRODUCT = re.compile(
    r"(?i)\b(?:продукт|товар|упаковк\w*|тюбик\w*|тубе|клей|молоко|йогурт)\b"
)
CARD = re.compile(r"(?i)\b(?:карт\w*|пан|pan|cvv|cvc)\b")


def addresses(text):
    parts = []
    for hit in WORD.finditer(text):
        token = hit[0].rstrip(".").casefold()
        role = MARKERS.get(token)
        if not role:
            continue
        a = hit.start()
        before = text[max(0, a - 32) : a]
        if role in ("city", "street"):
            if role == "city" and YEAR.search(before):
                continue
            m = NAME.match(text, hit.end())
            if not m:
                continue
            end = m.end()
            # Do not consume the next uppercase address abbreviation.
            last = m[1].split()[-1]
            if " " in m[1] and last.casefold() in MARKERS:
                end = len(text[: end - len(last)].rstrip())
            parts.append(
                (
                    a,
                    end,
                    role,
                    text[m.start(1) : end].casefold() in KNOWN
                    or bool(ADDRESS.search(before)),
                )
            )
        else:
            m = NUMBER.match(text, hit.end())
            if not m or CALENDAR.match(text, m.end()):
                continue
            attached = (
                parts
                and parts[-1][2] == "house"
                and re.fullmatch(r"[ \t,\u00a0]*", text[parts[-1][1] : a])
            )
            if (
                token == "кв"
                and not attached
                and (QUARTER.search(before) or YEAR.search(m[0]))
            ):
                continue
            if role in ("unit", "part") and attached:
                parts[-1] = (parts[-1][0], m.end(), "house", True)
            elif role != "part":
                parts.append((a, m.end(), "house", True))
    for i, (a, b, role, strong) in enumerate(parts):
        if role == "city" and not strong and (
            i + 1 == len(parts) or not re.fullmatch(r"[ \t,;]*", text[b : parts[i + 1][0]])
        ):
            continue
        yield a, b, {"city": "ГОРОД", "street": "УЛИЦА", "house": "ДОМ_КВАРТИРА"}[role]


def adjust(text, candidates, scores, threshold, net_floor=0.5, context_checks=True):
    """Return a fresh score map. Only uncorroborated neural spans get a higher floor."""
    out = {}
    for span, score in scores.items():
        a, b, k = span
        features = candidates[span]
        if (
            features.get("net")
            and not any(
                features.get(s) for s in ("old_ok", "field_ok", "lex_ok", "crf")
            )
            and score < net_floor
        ):
            continue
        if not context_checks:
            out[span] = score
            continue
        context = text[max(0, a - 52) : b + 52]
        if (
            k == "IP"
            and SHEETS.search(context)
            and not re.search(r"(?i)\bip\b", context)
        ):
            continue
        if k == "КАРТА_СРОК" and PRODUCT.search(context) and not CARD.search(context):
            continue
        if (
            k == "ТОКЕН"
            and text[a:b].casefold() == "authorization"
            and text[b:].lstrip().startswith(":")
        ):
            continue
        if (
            k == "ГОРОД"
            and YEAR.search(text[max(0, a - 10) : a])
            and text[a:b].lower().startswith("г.")
        ):
            continue
        out[span] = score
    for span in addresses(text):
        a, b, k = span
        if any(
            other != span and other[0] <= a and other[1] >= b and score > threshold
            for other, score in out.items()
        ):
            continue
        if any(
            other[2] == "МЕСТО_РОЖДЕНИЯ"
            and other[0] < b
            and a < other[1]
            and score > threshold
            for other, score in out.items()
        ):
            continue
        out[span] = max(out.get(span, 0), 0.99)
    return out
