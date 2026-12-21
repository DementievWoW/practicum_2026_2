"""Experimental text-only evidence. No example IDs, personal values or document cache."""

import json
import re
from functools import lru_cache
from pathlib import Path

from .literals import combine


@lru_cache(maxsize=1)
def titles():
    return frozenset(json.loads(Path(__file__).with_name("roles.json").read_text()))


proper = re.compile(r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?")
family = re.compile(
    r"(?:ов|ев|ёв|ин|ын|ский|ская|цкая|цкий|ова|ева|ёва|ина|ына|енко|ук|юк|ич)$", re.I
)
role_value = r"[а-яё]{2,30}(?:[ -][а-яё]{1,28}){0,6}"
title = re.compile(rf"(?<![а-яё]){role_value}", re.I)
job_clue = re.compile(
    r"\b(?:директор|врач|инженер|специалист|менеджер|кассир|бухгалтер|руководитель|редактор|начальник|технолог|секретарь|юрист|архитектор|библиотекарь|разработчик|администратор|аналитик|ассистент|координатор|консультант|водитель|экономист|врач|учитель|дизайнер|техник|методист|сотрудник|мастер|программист|инспектор|механик)\b",
    re.I,
)


def role_valid(value, strict):
    v = value.lower().replace("ё", "е")
    return bool(
        title.fullmatch(value)
        and (
            v in titles()
            or (
                not strict
                and job_clue.search(v)
                and not re.search(
                    r"\b(?:нет|ищем|нужен|работает|требуется|отдел|что|как|вместо|заменил|представляет|это|ваш|от|его|ее|мой|или|подписал|и)\b",
                    v,
                )
            )
        )
    )


quoted_role = re.compile(
    r'\b(?:должност[ьи]|позиц(?:ия|ии|ию)|роль|профессия)(?:[ \t]+(?:в штате|указан[ао]?|значится|записан[ао]?|как|занимаю|это)){0,4}[ \t:=—-]{1,8}[«“"](?P<value>[^»”"\r\n]{3,76})[»”"]',
    re.I,
)
prior_role = re.compile(
    r"(?i)\b(?:работаю|работает|трудится|тружусь|числюсь|числится)\s+(?:как|в качестве|на позиции|в должности)\s+(?P<value>[а-яё -]{3,76}?)(?:\s+в|\s+из)?\s*$"
)
after_role = re.compile(r"[ \t]*[—–:-][ \t]+(?P<value>[а-яёА-ЯЁ -]{3,76})(?=[!.,;\r\n]|$)")


def people(t, base, strict=False):
    items = sorted(base)
    out = set(base)
    proposals = set()
    for i, (a, b, k) in enumerate(items):
        if k == "ОТЧЕСТВО" and i >= 2 and not strict:
            (x, y, k1), (u, v, k2) = items[i - 2 : i]
            if (
                k1 == k2 == "ИМЯ"
                and t[y:u].isspace()
                and t[v:a].isspace()
                and proper.fullmatch(t[x:y])
                and family.search(t[x:y])
                and not family.search(t[u:v])
                and re.search(r"(?:ович|евич|овна|евна|ична|инична)$", t[a:b], re.I)
            ):
                out.remove((x, y, k1))
                out.add((x, y, "ФАМИЛИЯ"))
        if k not in ("ОРГАНИЗАЦИЯ", "БАНК"):
            continue
        if i:
            _, prev_end, prev_kind = items[i - 1]
            if prev_kind in ("ОТЧЕСТВО", "ФАМИЛИЯ", "ИМЯ") and a - prev_end <= 95:
                m = re.fullmatch(
                    r"[ \t]*[,—–-][ \t]*(?P<value>[а-яёА-ЯЁ -]{3,76}?)(?:[ \t]+(?:в|из|компании|фирмы))?[ \t]+",
                    t[prev_end:a],
                )
                if m and role_valid(m["value"], strict):
                    proposals.add(
                        (prev_end + m.start("value"), prev_end + m.end("value"), "ДОЛЖНОСТЬ")
                    )
        pos = max(0, a - 120)
        left = t[pos:a]
        m = prior_role.search(left)
        if m and role_valid(m["value"], strict):
            proposals.add((pos + m.start("value"), pos + m.end("value"), "ДОЛЖНОСТЬ"))
        if re.search(r"\b(?:должность|позиция|профессия|роль)\s+(?:в|у)\s*$", left, re.I):
            m = after_role.match(t, b)
            if m and role_valid(m["value"], strict):
                proposals.add((*m.span("value"), "ДОЛЖНОСТЬ"))
    for m in quoted_role.finditer(t):
        if role_valid(m["value"], strict):
            proposals.add((*m.span("value"), "ДОЛЖНОСТЬ"))
    return combine(out, proposals)


# A role alone, a single ambiguous number or an unlabeled literal is insufficient.
acct = re.compile(
    r"(?i)\b(?:логин(?:ом)?|уч[её]тн(?:ая|ой|ую) запис[ьи]|имя (?:пользователя|для входа)|аккаунт(?:а|ом)?|авторизова(?:ться|лся|лась)|вош[её]л|вошла|захожу)\b"
)
pwd = re.compile(
    r"(?i)\b(?:парол(?:ь|ем|я|ю)|секретн(?:ый|ая|ую) (?:код|фраза|комбинаци[яю]) (?:для входа|доступа|для авторизации))\b"
)
gap = re.compile(
    r'(?i)(?:[ \t:—–=\-«“"]|(?:у меня|у нас|в системе|при входе|пользователя|под именем|под|использую|мой|новый|задано|называется|указан[оа]?|записан[оа]?|выбран[оа]?|ввел[аи]?|значится|как|это|равен|стоит|был[аи]?|будет)\b){0,45}'
)
literal = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._!@#$%&*+/?=-]{2,79}")
pair = re.compile(
    r"""[«“"]([^»”"\s]{3,64})[»”"](?:[ \t]+и[ \t]+|[ \t]*[,/][ \t]*)[«“"]([^»”"\s]{4,80})[»”"][ \t]*[(—:-][ \t]*(логин|пароль)[ \t]+и[ \t]+(логин|пароль)(?:[ \t]+соответственно)?[).,;]""",
    re.I,
)


def plausible(k, v):
    if re.fullmatch(r"[^@ ]+@[^@ ]+\.\w+", v) or not re.search("[a-zA-Z]", v):
        return False
    if k == "ЛОГИН":
        return bool(
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{3,55}", v)
            and re.search(r"\d|[._-]", v)
            and not re.search(r"\.(?:pdf|txt|docx|ru|com|exe|jpg|org)$", v, re.I)
        )
    return len(v) >= 6 and any(c.isdigit() for c in v) and bool(re.search(r"[!@#$%&*+/?=._-]", v))


def credentials(t, base):
    out = set(base)
    candidates = set()

    def add(a, b, k):
        if not plausible(k, t[a:b]):
            return
        for x, y, z in base:
            if k == "ПАРОЛЬ" and z == "ОРГАНИЗАЦИЯ" and x <= a < b <= y and y - x <= b - a + 2:
                out.discard((x, y, z))
        candidates.add((a, b, k))

    for m in pair.finditer(t):
        if m[3].lower() == m[4].lower():
            continue
        for j in (1, 2):
            add(*m.span(j), m[j + 2].upper())
        for a, b, k in base:
            if (
                m.start() <= a < b <= m.end()
                and k in ("ЛОГИН", "ПАРОЛЬ")
                and t[a:b].rstrip(").,;").casefold() == "соответственно"
            ):
                out.discard((a, b, k))
    for kind, rx in [("ЛОГИН", acct), ("ПАРОЛЬ", pwd)]:
        for m in rx.finditer(t):
            start = gap.match(t, m.end(), min(len(t), m.end() + 52)).end()
            v = literal.match(t, start)
            if not v:
                continue
            a, b = v.span()
            if t[b : b + 1] and t[b] not in ' \r\n\t,;:»”").':
                continue
            b = a + len(t[a:b].rstrip(".,"))
            add(a, b, kind)
    return combine(out, candidates)


def augment(t, spans):
    return credentials(t, people(t, spans))
