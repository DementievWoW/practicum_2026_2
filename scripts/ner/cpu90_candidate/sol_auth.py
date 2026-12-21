"""Local credential field recognizers with explicit field semantics."""

import re

TOKEN = "ТОКЕН"
PASSWORD = "ПАРОЛЬ"
LOGIN = "ЛОГИН"
AUTH = {TOKEN, PASSWORD, LOGIN}
QUOTE = r'[«»“”"\']'
# Delimiters in ordinary prose are separate from credential punctuation.
VALUE = r'(?P<value>[^\s«»“”"\'<>;,()\[\]{}]+)'
LEFT = r"(?<![\w/?.&%-])"
RIGHT = r"(?![\w/-])"

CUES = (
    (TOKEN, "bearer", r"(?:authorization\s*:\s*)?bearer"),
    (
        TOKEN,
        "api_key",
        r"(?:api[ _-]?(?:key|token)|x-api-key|(?:секретный\s+)?ключ\s+(?:для\s+api|api))",
    ),
    (TOKEN, "jwt", r"jwt(?:[ -]token|[ -]токен)?"),
    (
        TOKEN,
        "access_token",
        r"(?:(?:access|auth(?:entication|orization)?|session|refresh|security|service)\s*[_ -]?token|токен(?:\s+(?:доступа|авторизации|аутентификации|сессии|обновления|сервиса))?|(?:секретный\s+)?ключ\s+(?:доступа|авторизации|аутентификации|сессии)|сессионный\s+ключ)",
    ),
    (
        PASSWORD,
        "password_field",
        r"(?:(?:sign[ -]in|login|account)\s+password|password(?:\s+for\s+(?:authentication|sign[ -]in|login))?|passwd|pwd|(?:секретный\s+)?пароль(?:\s*,\s*указанный\s+при\s+входе|\s+(?:к\s+уч[её]тной\s+записи|для\s+входа|для\s+аутентификации))?)",
    ),
    (
        LOGIN,
        "username_field",
        r"(?:user[ _-]?name|user\s+id\s+for\s+sign[ -]in|account\s+name|login(?:\s+name)?|логин(?:\s+(?:пользователя|сотрудника))?|имя\s+(?:уч[её]тной\s+записи|для\s+входа|пользователя)|идентификатор\s+пользователя\s+для\s+входа)",
    ),
    (
        LOGIN,
        "login_action",
        r"(?:sign\s+in\s+as|log(?:ged)?\s+in\s+as|login\s+as|войдите\s+как|войти\s+как|авторизуйтесь\s+как|под\s+логином|с\s+логином)",
    ),
    (PASSWORD, "password_action", r"(?:with\s+password|с\s+паролем|используя\s+пароль)"),
)

# Field descriptions and verbs may bridge the cue and the value.  These are
# bounded syntactic connectors rather than arbitrary gaps.
BRIDGE = rf"""(?:{QUOTE}\s*)?(?:\s*\(\s*(?:filled\s+field|заполненное\s+поле)\s*\))?(?:\s*(?:[:=|→—–-]|,\s*(?:enter|use|введите)\b|(?:значение|запись|записано|внесено|подтверждено|указано|is|was|equals|enter|use)\b)\s*)?(?:{QUOTE}\s*)?"""
QUESTION = r"(?:\?\s*(?:[—–-]\s*)?)"
REVERSE = rf"\s*(?:{QUOTE}\s*)?(?:\(\s*|(?:for|under|as|в\s+позиции|в\s+поле|в\s+строке)\s+(?:{QUOTE}\s*)?)"
PATTERNS = [
    (
        label,
        subtype,
        re.compile(
            LEFT + "(?:" + cue + ")" + RIGHT + r"\s*(?:" + QUESTION + "|" + BRIDGE + ")" + VALUE,
            re.I,
        ),
        re.compile(
            r"(?<![\w@=/?.&%-])"
            + VALUE
            + REVERSE
            + "(?:"
            + cue
            + ")"
            + RIGHT
            + rf"(?:\s*{QUOTE})?(?=\s*(?:[).;,\n]|$))",
            re.I,
        ),
    )
    for label, subtype, cue in CUES
]
JWT = re.compile(
    r"(?<![\w@=/?&%-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![\w.-])"
)
KNOWN_NONVALUES = frozenset(
    "is are was were enter use required incorrect invalid valid empty reset changed expired missing forgotten provided needed here there field name value string hash digest checksum account access api bearer token password login username example none null true false pending denied blocked generated redacted hidden masked displayed omitted забыли нужен требуется неверен верен указан введён указанное отсутствует сброшен заблокирован истёк заменён изменён пустой скрыт поле строка значение запись ввести ввод пароль логин токен доступ имя пользователь нет да пример парольное почты заявки номер хеш указан номером".split()
)


def _shape(value, label, explicit):
    if len(value) < 3 or len(value) > 1024 or value.lower() in KNOWN_NONVALUES:
        return False
    if (
        re.search(r"[@]([^@.\s]+\.)+[a-zа-я]{2,}$", value, re.I)
        or "://" in value
        or re.search(r"[?&][\w.-]+=", value)
    ):
        return False
    if "=" in value.rstrip("=") or value.startswith(("/", "?", "&")):
        return False
    letters = any(c.isalpha() for c in value)
    digits = any(c.isdigit() for c in value)
    symbols = any(not c.isalnum() for c in value)
    if label == TOKEN:
        return (
            len(value) >= 8 and letters and (digits or symbols or (explicit and len(value) >= 16))
        )
    if label == PASSWORD:
        return len(value) >= 4 and (digits or symbols or (explicit and len(value) >= 6))
    if not re.fullmatch(r"[\w.-]+", value) or not letters or value.startswith((".", "-")):
        return False
    # Plain account names are common, but need an actual labeled field or a
    # sign-in action.  Sentence fragments following a noun are weak evidence.
    return len(value) >= 3 and (digits or symbols or explicit)


def _blocked_context(text, start, end):
    prefix = text[max(0, start - 150) : start]
    if re.search(r"[^\s]+[?&][\w.-]+=$", prefix) or re.search(
        r"\b(?:https?://|www\.)[^\s]+$", prefix, re.I
    ):
        return True
    if re.search(r"[\w.-]=$", prefix) and not re.search(
        r"\b(?:password|passwd|pwd|login|username|api[_-]?key|access[_-]?token|auth[_-]?token|token)=$",
        prefix,
        re.I,
    ):
        return True
    return False


def _candidate(text, match, label, subtype, reverse=False):
    start, end = match.span("value")
    v = text[start:end]
    # A final sentence stop or closing field punctuation is not a credential.
    if v.endswith(".") or (
        label == TOKEN
        and v.endswith("?")
        and not reverse
        and text[end : end + 1] not in ("»", "”", '"')
    ):
        if reverse:
            return None
        end -= 1
        v = text[start:end]
    if not v or _blocked_context(text, start, end):
        return None
    cue_part = text[end : match.end()] if reverse else text[match.start() : start]
    explicit = (
        reverse
        or bool(
            re.search(
                r'[:=|→—–«"?]|\b(?:enter|as|значение|запись|записано|внесено|подтверждено|указано|is)\b',
                cue_part,
                re.I,
            )
        )
        or subtype in {"bearer", "login_action", "password_action"}
    )
    if not _shape(v, label, explicit):
        return None
    if not explicit and label == LOGIN and v[0].isupper() and v.isalpha():
        return None
    if not explicit and re.match(r"\w+$", v) and label == TOKEN:
        return None
    before_cue = text[max(0, match.start() - 150) : match.start()]
    if re.search(r"\b(?:cookie|set-cookie)\s*[:=]\s*$", before_cue, re.I):
        return None
    if label == PASSWORD and re.search(r"\b(?:логин\s+и|login\s+and)\s*$", before_cue, re.I):
        return None
    if (
        not reverse
        and "=" in cue_part
        and re.search(
            r"\b(?:cookie|set-cookie)\s*:\s*[\w.-]+=[^\s;]+(?:;\s*[\w.-]+=[^\s;]+)*;\s*$",
            before_cue,
            re.I,
        )
    ):
        return None
    return start, end, label


def extend(text, predictions, trace=None):
    result = set(predictions)
    # Status markers in credentials are examples of absence, not secret values.
    for a, b, k in predictions:
        if k == TOKEN and text[a:b].casefold() in {
            "redacted",
            "masked",
            "hidden",
            "удалён",
            "скрыт",
        }:
            result.discard((a, b, k))
    candidates = []
    for match in JWT.finditer(text):
        if not _blocked_context(text, *match.span()):
            candidates.append((match.span() + (TOKEN,), "jwt_structure", 0))
    for label, subtype, forward, reverse in PATTERNS:
        for pattern, is_reverse in ((forward, False), (reverse, True)):
            for match in pattern.finditer(text):
                span = _candidate(text, match, label, subtype, is_reverse)
                if span:
                    candidates.append(
                        (span, subtype, 1 if label == TOKEN else 2 if label == PASSWORD else 3)
                    )
    for span, subtype, priority in sorted(
        candidates, key=lambda x: (x[2], x[0][0], -(x[0][1] - x[0][0]))
    ):
        if span in result:
            continue
        s, e, label = span
        overlaps = {p for p in result if p[0] < e and s < p[1]}
        # Strong credential cues can repair a mistaken credential label or
        # fill in a truncated credential, without displacing other classes.
        if overlaps:
            if any(p[2] not in AUTH or not (s <= p[0] and p[1] <= e) for p in overlaps):
                continue
            if any(p[2] == TOKEN and label != TOKEN for p in overlaps):
                continue
        result.difference_update(overlaps)
        result.add(span)
        if trace is not None:
            trace[span] = subtype
    return result
