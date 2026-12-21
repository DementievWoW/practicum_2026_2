"""Recognize complete identifying cookie name/value pairs."""

import re

_PAIR = re.compile(
    r"(?<![\w?&./:@%#=-])(?P<name>[A-Za-z0-9!#$%&*+.^_`|~-]{1,128})="
    r"(?P<value>\"[A-Za-z0-9!#$%&()*+./:<=>?@\[\]^_`{|}~-]{4,512}\"|"
    r"[A-Za-z0-9_~+/%-][A-Za-z0-9_~+./%:=@-]{2,510}[A-Za-z0-9_~+/%=-])"
    r"(?![\w~+/%=-])"
)
_COOKIE = re.compile(r"(?<![\w-])(?:set-)?cookies?\b|\bкуки(?:-файл\w*)?\b", re.I)
_HEADER = re.compile(
    r"(?<![\w-])(?P<kind>set-cookie|cookies?|cookie[ \t]+header)[ \t]*:[ \t]*", re.I
)
_BOUNDARY = re.compile(r"[;!?|\r\n]|[.](?:\s|$)")
_SETTINGS = {
    "path",
    "domain",
    "expires",
    "max-age",
    "samesite",
    "httponly",
    "secure",
    "priority",
    "partitioned",
    "theme",
    "language",
    "lang",
    "locale",
    "timezone",
    "currency",
    "consent",
    "cookieconsent",
    "cookie_consent",
    "preferences",
    "font",
    "fontsize",
    "color",
    "analytics",
    "tracking",
    "marketing",
    "version",
    "enabled",
    "disabled",
    "mode",
    "format",
    "accept",
    "policy",
}
_IDENTITY = {
    "sid",
    "session",
    "sessionid",
    "sessid",
    "uid",
    "userid",
    "user",
    "username",
    "identity",
    "clientid",
    "visitorid",
    "phpsessid",
    "jsessionid",
    "_ym_uid",
    "_ga",
    "_gid",
    "connect.sid",
    "asp.net_sessionid",
    "laravel_session",
}
_TOKEN_ROLE = {
    "token",
    "auth",
    "jwt",
    "csrf",
    "xsrf",
    "access",
    "refresh",
    "bearer",
    "csrftoken",
    "idtoken",
}
_JWT = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")
_TOKEN_PREFIX = re.compile(
    r"(?:glpat-[A-Za-z0-9_-]{16,}|xox[abopsr]-[A-Za-z0-9-]{10,}|"
    r"(?:sk|rk)_(?:live|test|prod)_[A-Za-z0-9]{10,}|gh[pousr]_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|gd_pat_[A-Za-z0-9]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"ya29\.[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{20,})"
)
_EMPTY = re.compile(
    r"(?:null|none|nil|undefined|false|true|empty|deleted|redacted|expired|n/a|0+|\*+)", re.I
)
_UNRELATED = re.compile(
    r"(?:\b(?:url|href|query(?: parameter)?|variable|assignment|environment|build|setting|option|parameter|config(?:uration)?|переменн\w*|параметр\w*|настройк\w*|адрес|ссылк\w*)\b)",
    re.I,
)
_NEGATED = re.compile(
    r"\b(?:disabled|deactivated|not used|отключен\w*|выключен\w*|не использ\w*)\b", re.I
)
_URL_PART = re.compile(r"(?i)(?:\b[a-z][a-z0-9+.-]*://|www\.|[?&])\S*$")
_REPLACEABLE = {"ЛОГИН", "ТОКЕН", "COOKIE"}


def _context(text, start, end):
    left_full = text[max(0, start - 100) : start]
    left = _BOUNDARY.split(left_full)[-1]
    # Field labels often occupy a separate line from their values.
    if not left.strip(" \t\"'«»"):
        previous = re.search(r"([^;!?|\r\n]+)\r?\n[\t \"'«»]*$", left_full)
        if previous and re.search(r"[:=—-]\s*$", previous[1]):
            left = previous[1]
    wrapped = re.search(
        r"((?:cookies?|куки)\s*\r?\n[ \t]*(?:session|browser|value|name|pair|сеанс\w*|сесси\w*|браузер\w*|значени\w*|пара|файл\w*)[ \t]*[:=—-][ \t]*)$",
        left_full,
        re.I,
    )
    if wrapped:
        left = wrapped[1]
    right = _BOUNDARY.split(text[end : end + 85])[0]
    for cue in reversed(list(_COOKIE.finditer(left))):
        gap = left[cue.end() :]
        if len(gap) <= 68 and not _UNRELATED.search(gap) and not _NEGATED.search(gap):
            if "=" not in gap and not re.search(
                r"\b(?:password|пароль|логин|login|api key|токен доступа)\b", gap, re.I
            ):
                return True
    for cue in _COOKIE.finditer(right):
        gap = right[: cue.start()]
        if (
            len(gap) <= 56
            and "=" not in gap
            and not _UNRELATED.search(gap)
            and not _NEGATED.search(gap)
        ):
            return True

    # Later cookie pairs belong to a Cookie header only when separated by ';'.
    # A Set-Cookie header has exactly one value followed by directives.
    line_start = max(text.rfind("\n", 0, start), text.rfind("\r", 0, start)) + 1
    line = text[line_start:start]
    for header in reversed(list(_HEADER.finditer(line))):
        if header["kind"].lower() == "set-cookie":
            continue
        remainder = line[header.end() :]
        if re.fullmatch(r"\s*(?:[A-Za-z0-9!#$%&*+.^_`|~-]+=[^\s;]+\s*;\s*)+", remainder):
            return True
    return False


def _subtype(name, value):
    name = name.lower()
    parts = set(re.split(r"[._-]+", name))
    raw = value.strip('"')
    if name in _SETTINGS or re.match(
        r"^(?:cookie[-_])?(?:settings|consent|preferences|theme|locale|language)(?:[-_]|$)", name
    ):
        return None
    if _EMPTY.fullmatch(raw) or len(raw) < 4:
        return None
    token_shape = bool(_JWT.fullmatch(raw) or _TOKEN_PREFIX.fullmatch(raw))
    identity = bool(
        parts & _IDENTITY
        or name in _IDENTITY
        or "sessionid" in name
        or name.endswith(("_id", "-id"))
    )
    token_role = bool(parts & (_TOKEN_ROLE - {"auth"}) or name in _TOKEN_ROLE - {"auth"})
    # A session ID with auth in its name remains an identity cookie unless
    # the cookie value itself has a token format.
    auth_role = "auth" in parts and not identity
    if token_shape or ((token_role or auth_role) and len(raw) >= 8):
        return "token_cookie"
    if identity:
        return "identity_cookie"
    distinct = len(set(raw))
    if (
        len(raw) >= 8
        and distinct >= 5
        and any(c.isdigit() for c in raw)
        and any(c.isalpha() for c in raw)
    ):
        return "identity_cookie"
    return None


def extend(text, predictions, trace=None):
    """Preserve independent predictions and replace only wholly contained label fragments."""
    result = set(predictions)
    # Discard settings and explicit tombstones even when the previous detector
    # marked the first header field indiscriminately.
    for a, b, k in predictions:
        if k != "COOKIE":
            continue
        m = _PAIR.fullmatch(text[a:b])
        if m and (m["name"].lower() in _SETTINGS or _EMPTY.fullmatch(m["value"].strip('"'))):
            result.discard((a, b, k))
    for match in _PAIR.finditer(text):
        # A field such as "HTTP=sid=..." encloses the actual name/value pair.
        if match["name"].lower() in {"http", "cookie", "cookies"}:
            inner = _PAIR.fullmatch(match["value"])
            if inner and _context(text, *match.span()):
                offset = match.start("value")
                sub = _subtype(inner["name"], inner["value"])
                if sub and not _URL_PART.search(text[max(0, match.start() - 200) : match.start()]):
                    span = offset, match.end("value"), "COOKIE"
                    conflicts = {p for p in result if p[0] < span[1] and span[0] < p[1]}
                    if all(
                        match.start() <= p[0] and p[1] <= match.end() and p[2] in _REPLACEABLE
                        for p in conflicts
                    ):
                        result.difference_update(conflicts)
                        result.add(span)
                        if trace is not None:
                            trace[span] = sub
                continue
        start, end = match.span()
        if _URL_PART.search(text[max(0, start - 200) : start]):
            continue
        subtype = _subtype(match["name"], match["value"])
        if subtype is None or not _context(text, start, end):
            continue
        candidate = start, end, "COOKIE"
        if candidate in result:
            continue
        overlaps = {span for span in result if span[0] < end and start < span[1]}
        if any(
            not (start <= span[0] < span[1] <= end and span[2] in _REPLACEABLE) for span in overlaps
        ):
            continue
        result.difference_update(overlaps)
        result.add(candidate)
        if trace is not None:
            for span in overlaps:
                trace.pop(span, None)
            trace[candidate] = subtype
    return result
