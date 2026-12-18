"""Text-only dispute features; offsets are half-open Unicode code-point offsets.

No model, corpus, lexicon, or evaluation inputs are imported. Feature values are
observations, not probabilities or independent votes. Missing evidence is unknown.
"""

import re


MAX_WINDOW = 1200  # Context budget; an oversized candidate is never truncated.
_ABBREVIATIONS = frozenset((
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "etc", "vs", "e.g", "i.e",
    "г", "ул", "д", "кв", "им", "стр", "рис", "т.е", "т.д", "т.п",
))
_URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.I)
_DATE = re.compile(r"(?<!\w)(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}-\d{2}-\d{2})(?!\w)")
_EXPIRY = re.compile(r"(?<!\w)(?:0?[1-9]|1[0-2])[/.-]\d{2}(?![\w/.-])")
_ATOM = r"[\w@][\w.@+/-]*"

# These are domain hypotheses, not lists of entities. Alternatives intentionally
# include non-PII interpretations, which must not themselves become labels.
_DOMAINS = {
    "birth": (r"date of birth|birth\s*date|born|dob|дата рождения|родил\w*", {"ДАТА_РОЖДЕНИЯ"}),
    "document_date": (r"document date|issue date|issued|invoice date|дата (?:выдачи|документа|договора)|выдан\w*", set()),
    "card_expiry": (r"card expir\w*|valid thru|valid through|срок (?:действия )?карт\w*|карта годна до", {"КАРТА_СРОК"}),
    "product_expiry": (r"product expir\w*|best before|use by|срок годности|годен до", set()),
    "login": (r"login|username|user name|логин|имя пользователя", {"ЛОГИН"}),
    "token": (r"(?:access[ _-]?)?token|api[ _-]?key|bearer|токен|ключ api", {"ТОКЕН"}),
    "password": (r"password|пароль", {"ПАРОЛЬ"}),
    "first_name": (r"first name|given name|имя", {"ИМЯ"}),
    "surname": (r"surname|last name|фамилия", {"ФАМИЛИЯ"}),
    "patronymic": (r"patronymic|отчество", {"ОТЧЕСТВО"}),
    "person": (r"person(?:'s)? name|full name|фио|зовут", {"ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО"}),
    "city": (r"city|town|город", {"ГОРОД", "МЕСТОПОЛОЖЕНИЕ"}),
    "country": (r"country|страна", {"СТРАНА", "МЕСТОПОЛОЖЕНИЕ"}),
    "street": (r"street|улица|ул\.", {"УЛИЦА"}),
    "address": (r"address|адрес", {"УЛИЦА", "ДОМ_КВАРТИРА", "ИНДЕКС", "ГОРОД", "СТРАНА", "МЕСТОПОЛОЖЕНИЕ"}),
    "geo": (r"coordinates|latitude|longitude|координаты|широта|долгота", {"ГЕОЛОКАЦИЯ"}),
    "product": (r"product name|brand name|название (?:товара|продукта)|марка товара", set()),
}
_CUE = re.compile(
    r"(?<!\w)(?:" + "|".join(f"(?P<{key}>{pattern})" for key, (pattern, _) in _DOMAINS.items()) + r")(?!\w)", re.I,
)
_NEGATION = re.compile(r"(?:\bnot|\bno|\bnever|\bне|\bнет|\bбез)\s+(?:(?:a|an|the|это)\s+)?$", re.I)
_CONNECTORS = frozenset(("is", "was", "a", "an", "the", "on", "of", "user", "value",
                         "equals", "not", "это", "не", "значение", "указано", "в", "от"))
_ALIASES = {"DOB": "ДАТА_РОЖДЕНИЯ", "CARD_EXPIRY": "КАРТА_СРОК", "LOGIN": "ЛОГИН",
            "TOKEN": "ТОКЕН", "FIRST_NAME": "ИМЯ", "SURNAME": "ФАМИЛИЯ",
            "CITY": "ГОРОД", "ADDRESS": "УЛИЦА", "GEO": "ГЕОЛОКАЦИЯ"}


def _validate(text, a, b):
    if not 0 <= a < b <= len(text):
        raise ValueError("Expected a nonempty half-open span within text")


def _sentences(text):
    """Keep line boundaries, but don't split decimal, initial, or URL dots."""
    urls = iter(_URL.finditer(text))
    url = next(urls, None)
    cuts = [0]
    for match in re.finditer(r"[.!?]+|\r?\n", text):
        a, b = match.span()
        while url and url.end() <= a:
            url = next(urls, None)
        if url and url.start() <= a < url.end():
            # A terminal punctuation mark following a URL still ends a sentence.
            if a < url.start() + len(url[0].rstrip('.!?')):
                continue
        if match[0] == ".":
            if a and b < len(text) and text[a - 1].isdigit() and text[b].isdigit():
                continue
            prefix = re.search(r"([\w.]+)$", text[:a])
            word = prefix[1].casefold() if prefix else ""
            if word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
                continue
            if b < len(text) and not text[b].isspace():
                continue
        if b > cuts[-1]:
            cuts.append(b)
    if cuts[-1] != len(text):
        cuts.append(len(text))
    return list(zip(cuts, cuts[1:]))


def _bounds(text, a, b, wide):
    spans = _sentences(text)
    first = next(i for i, (_, end) in enumerate(spans) if end > a)
    last = next(i for i, (_, end) in enumerate(spans) if end >= b)
    return spans[max(0, first - int(wide))][0], spans[min(len(spans) - 1, last + int(wide))][1]


def window(text: str, a: int, b: int, wide: bool) -> str:
    """Mark exactly this occurrence; wide adds the previous/following sentence.

    Output is at most max(MAX_WINDOW, candidate length + 7) characters. Context
    is clipped symmetrically, donating unused space to the other side. A span
    crossing sentence/line boundaries is always retained in full.
    """
    _validate(text, a, b)
    lo, hi = _bounds(text, a, b, wide)
    budget = max(0, MAX_WINDOW - (b - a) - 7)
    left = min(a - lo, budget // 2)
    right = min(hi - b, budget - left)
    left = min(a - lo, budget - right)
    return text[a - left:a] + "[C]" + text[a:b] + "[/C]" + text[b:b + right]


def _observations(text, a, b):
    lo, hi = _bounds(text, a, b, False)
    # Clauses/fields delimit ownership even for repeated identical values.
    clause_lo = lo
    separators = list(re.finditer(r"[;,|\r\n]|\b(?:and|а также|и)\b", text[lo:hi], re.I))
    for separator in separators:
        x, y = lo + separator.start(), lo + separator.end()
        if y <= a:
            clause_lo = y
        elif x >= b:
            hi = x
            break
    lo = clause_lo
    start, end = max(lo, a - 100), min(hi, b + 100)
    cues = [m for m in _CUE.finditer(text, start, end) if m.end() <= a or m.start() >= b]
    before = [m for m in cues if m.end() <= a]
    after = [m for m in cues if m.start() >= b]
    selected = (before[-1:] + after[:1])
    for cue in selected:
        if cue.start() >= b and re.match(r"\s*[:=]\s*\S", text[cue.end():end]):
            continue
        gap = text[cue.end():a] if cue.end() <= a else text[b:cue.start()]
        # A cue separated by another value belongs to that value, not this one.
        if _DATE.search(gap) or _EXPIRY.search(gap) or re.search(r"\d|[:=]", gap.strip(" :=\t\"'")):
            continue
        words = re.findall(r"\w+", gap.casefold())
        if len(words) > 4 or any(word not in _CONNECTORS for word in words):
            continue
        negated = bool(_NEGATION.search(text[max(start, cue.start() - 24):cue.start()])
                       or re.search(r"\b(?:not|не)\b", gap, re.I))
        yield cue.lastgroup, negated
    # Only explicit references or value-free field headings can cross sentences.
    wide_lo, wide_hi = _bounds(text, a, b, True)
    current_lo, current_hi = _bounds(text, a, b, False)
    for neighbor, previous in ((text[wide_lo:current_lo], True), (text[current_hi:wide_hi], False)):
        neighbor = neighbor.strip()
        hits = list(_CUE.finditer(neighbor))
        if not hits:
            continue
        skeleton = _CUE.sub("HYPOTHESIS", neighbor)
        heading = previous and re.fullmatch(r"HYPOTHESIS\s*[:=]", skeleton)
        reference = re.fullmatch(
            r"(?:this|that|it|это|этот|эта|the value (?:above|below))\s+"
            r"(?:(?:is|was|есть)\s+)?(?:(?:not|не)\s+)?(?:(?:a|an|the)\s+)?HYPOTHESIS[.!?]?",
            skeleton, re.I,
        )
        if not heading and not reference:
            continue
        for cue in hits:
            yield cue.lastgroup, bool(_NEGATION.search(neighbor[max(0, cue.start() - 24):cue.start()]))


def evidence(text: str, a: int, b: int, label: str, objections: bool) -> dict[str, float]:
    """Sparse binary domain observations signed relative to the queried label.

    Positive-only mode omits counterevidence; signed mode includes it as -1.
    No absent cue is a negative feature. Repetition never increases magnitude.
    """
    _validate(text, a, b)
    label = _ALIASES.get(label.upper(), label.upper())
    result = {}
    for domain, negated in _observations(text, a, b):
        compatible = label in _DOMAINS[domain][1]
        # Negating an alternative does not establish the requested hypothesis.
        if negated and not compatible:
            continue
        sign = 1.0 if compatible and not negated else -1.0
        if sign > 0 or objections:
            key = "hypothesis:" + domain
            result[key] = min(result.get(key, sign), sign)
    value = text[a:b]
    patterns = {"ДАТА_РОЖДЕНИЯ": _DATE, "КАРТА_СРОК": _EXPIRY,
                "EMAIL": re.compile(r"[\w.+-]+@[\w.-]+\.[^\W\d_]{2,}"),
                "URL": _URL}
    if label in patterns and patterns[label].fullmatch(value):
        result["format:" + label] = 1.0
    return result


def proposals(text: str) -> set[tuple[int, int, str]]:
    """Shared, model-independent dispute pool, not final entity predictions.

    Ambiguous syntax deliberately proposes alternate typed hypotheses. Domain
    phrases add spans even if no base recognizer proposed them.
    """
    found = set()
    for pattern, labels in ((_DATE, ("ДАТА_РОЖДЕНИЯ",)), (_EXPIRY, ("КАРТА_СРОК",))):
        for match in pattern.finditer(text):
            found.update((match.start(), match.end(), label) for label in labels)
    for cue in _CUE.finditer(text):
        tail = text[cue.end():]
        match = re.match(r"[ \t]*(?:[:=]|is\b|это\b)?[ \t]*[\"']?(?P<value>" + _ATOM + r")", tail, re.I)
        if not match:
            continue
        a = cue.end() + match.start("value")
        b = cue.end() + match.end("value")
        b = a + len(text[a:b].rstrip(".,/"))
        if a == b:
            continue
        domain = cue.lastgroup
        labels = set(_DOMAINS[domain][1])
        if domain in {"birth", "document_date"}:
            labels.add("ДАТА_РОЖДЕНИЯ")
        if domain in {"card_expiry", "product_expiry"}:
            labels.add("КАРТА_СРОК")
        if domain in {"login", "token"}:
            labels.update(("ЛОГИН", "ТОКЕН"))
        if domain in {"first_name", "surname", "person", "city", "country", "street", "address", "product"}:
            labels.update(("ИМЯ", "ФАМИЛИЯ", "ГОРОД", "УЛИЦА"))
        found.update((a, b, label) for label in labels)
    return found
