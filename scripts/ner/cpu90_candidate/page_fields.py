"""Refine spans of organisations, job titles and addresses in a PDF."""

import re

from cpu90_pages import LEGAL
from pii_rules import BANK_WORD

short_legal = re.compile(
    r'(?<!\w)(?:Ассоциация|Партн[её]рство|Союз|Объединение|Кооператив|Фонд|Коллегия|Гильдия|Федерация|Консорциум|Концерн|Холдинг)[ \t]+[«"][^«»"\n]{2,90}[»"]'
)
role = re.compile(
    r"(?i)^(?P<value>(?:(?:генеральный|исполнительный|управляющий|коммерческий|финансовый|технический|заместитель)[ ]+)?(?:директор[а]?|руководитель|председатель|начальник|управляющий|бухгалтер))"
    r"(?: [а-яё-]{3,30}){0,2} (?:организации|предприятия|компании|учреждения|общества|фирмы|корпорации)$"
)
house = re.compile(
    r"(?i)(?<!\w)(?:дом|д\.)[ ]*\d{1,4}[а-яёa-z]?(?:/\d+)?"
    r"(?:[ ]*,?[ ]+(?:корп(?:ус)?|кор|к|строение|стр|кв(?:артира)?|оф(?:ис)?|пом(?:ещение)?)\.?[ ]*\d{1,4}[а-яёa-z]?(?:/\d+)?){1,5}(?!\w)"
)


def improve(text, spans, categories):
    old = {(a, b, e["type"]): e for a, b, e in spans}
    found = set(old)
    for a, b, k in old:
        if k != "ДОЛЖНОСТЬ":
            continue
        match = role.fullmatch(text[a:b])
        if match:
            found.discard((a, b, k))
            found.add((a, a + match.end("value"), k))
    flat = text.replace("\n", " ")
    for rx, s in [(LEGAL, flat), (short_legal, text)]:
        for m in rx.finditer(s):
            a, b = m.span()
            if BANK_WORD.search(m[0]) or text[a:b].count("\n") > 2:
                continue
            occupied = {u for u in found if u[0] < b and a < u[1]}
            if not all(
                a <= x < y <= b
                and k in ("УЛИЦА", "ГОРОД", "ИМЯ", "ФАМИЛИЯ", "ОРГАНИЗАЦИЯ", "МЕСТОПОЛОЖЕНИЕ")
                for x, y, k in occupied
            ):
                continue
            found.difference_update(occupied)
            found.add((a, b, "ОРГАНИЗАЦИЯ"))
    for m in house.finditer(text):
        a, b = m.span()
        occupied = {u for u in found if u[0] < b and a < u[1]}
        if occupied and all(a <= x < y <= b and k == "ДОМ_КВАРТИРА" for x, y, k in occupied):
            found.difference_update(occupied)
            found.add((a, b, "ДОМ_КВАРТИРА"))
    return [
        (a, b, old.get((a, b, k), dict(type=k, category=categories[k], confidence=0.8)))
        for a, b, k in sorted(found)
    ]
