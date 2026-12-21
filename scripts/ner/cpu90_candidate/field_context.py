"""Experimental dialogue-role guard and literal unquoted fields of a log line."""

import re

from .literals import combine, normalize, valid

speaker = re.compile(
    r"(?im)^[ \t]*(оператор|консультант|менеджер|диспетчер|агент|operator|agent|support)[ \t]*:[^\r\n]*[?][ \t]*\r?\n[ \t]*(?:абонент|клиент|собеседник|ответ|пользователь|reply|answer|customer|user)[ \t]*:"
)
log_start = re.compile(r"(?im)^(?=[^\r\n]{0,80}\b(?:INFO|WARN|ERROR|DEBUG|TRACE|NOTICE)\b)[^\r\n]+")
plain = re.compile(r'(?<!\S)([\w-]{1,48})=([^\s"\'\\,;]{2,180})(?=\s|$)')
types = {
    "login": "ЛОГИН",
    "username": "ЛОГИН",
    "user": "ЛОГИН",
    "email": "EMAIL",
    "ip": "IP",
    "client ip": "IP",
    "mac": "MAC",
    "cookie": "COOKIE",
    "token": "ТОКЕН",
    "access token": "ТОКЕН",
    "password": "ПАРОЛЬ",
}


def refine(text, spans):
    roles = {m.span(1) for m in speaker.finditer(text)}
    keep = {(a, b, k) for a, b, k in spans if not (k == "ДОЛЖНОСТЬ" and (a, b) in roles)}
    extra = set()
    if "=" in text:
        for line in log_start.finditer(text):
            for m in plain.finditer(text, *line.span()):
                key = normalize(m[1])
                k = types.get(key)
                if k and valid(k, m[2]):
                    if k == "ЛОГИН" and (
                        "@" in m[2]
                        or m[2].isdigit()
                        or m[2].lower() in {"system", "root", "anonymous", "unknown"}
                    ):
                        continue
                    extra.add((*m.span(2), k))
    return combine(keep, extra)
