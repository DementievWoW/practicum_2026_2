"""Small log grammar for a status phrase, a server product and a named user field."""

import re

from .log_guard import LEXICAL, phrases, rejection

# Only values in the same line as another log field. Never infer a login from a fragment.
LOGIN = re.compile(r"""(?ix)(?:^|[\s,;|])(?:auth_user|authenticated_user|remote_user|auth_username)
    [ \t]*=[ \t]*(?P<q>["']?)(?P<user>[a-z][a-z0-9_.-]{1,63})(?P=q)(?=$|[\s,;|])""")
LOG = re.compile(
    r"(?i)(?:^|[\s,;|])(?:remote_addr|src_ip|client_ip|status|http_status|method|request_id|trace_id)\s*="
)
PLACEHOLDER = frozenset(
    "null none undefined unknown anonymous missing redacted false true hidden n.a. n/a".split()
)
STATUS = re.compile(
    r"(?i)(?:^|[\s,;|])(?:http[_-]?)?(?:response[_-]?)?status(?:[_-]?code)?\s*[:=]\s*([1-5]\d\d)\s+"
)
SERVER = re.compile(r"(?i)^\s*(?:server|user-agent|x-powered-by)\s*:\s*")
PRODUCT = re.compile(
    r"(?i)(?:nginx|apache|gunicorn|uvicorn|caddy|envoy|jetty|tomcat|openssh|iis|microsoft-iis|php|curl|wget)/\d+(?:\.\d+){1,4}(?![\w/.-])"
)
PRODUCT_TYPES = LEXICAL | {"ДОМ_КВАРТИРА", "IP", "ДАТА_РОЖДЕНИЯ"}


def inside_header(line, start, end, kind):
    if kind in LEXICAL:
        for item in STATUS.finditer(line):
            phrase = phrases().get(item[1])
            if not phrase:
                continue
            left = item.end()
            right = left + len(phrase)
            if (
                left <= start < end <= right
                and line[left:right].casefold() == phrase
                and (right == len(line) or line[right] in " .,;|!?\t")
            ):
                return "status-field"
    if kind in PRODUCT_TYPES:
        prefix = SERVER.match(line)
        if prefix:
            product = PRODUCT.match(line, prefix.end())
            if product and product.start() <= start < end <= product.end():
                return "server-product"
    return None


def adjust(text, spans):
    out = set()
    for a, b, kind in spans:
        if rejection(text, (a, b, kind)):
            continue
        if kind in PRODUCT_TYPES:
            begin = (
                max(text.rfind("\n", max(0, a - 240), a), text.rfind("\r", max(0, a - 240), a)) + 1
            )
            if a - begin > 240:
                begin = a - 240
            line = text[begin : b + 100].split("\n", 1)[0].split("\r", 1)[0]
            if inside_header(line, a - begin, b - begin, kind):
                continue
        out.add((a, b, kind))
    if "_user" not in text.casefold():
        return out
    offset = 0
    for line in text.splitlines(keepends=True):
        if LOG.search(line):
            for m in LOGIN.finditer(line):
                if m["user"].casefold() in PLACEHOLDER:
                    continue
                a, b = (offset + x for x in m.span("user"))
                if not any(x < b and a < y for x, y, _ in out):
                    out.add((a, b, "ЛОГИН"))
        offset += len(line)
    return out
