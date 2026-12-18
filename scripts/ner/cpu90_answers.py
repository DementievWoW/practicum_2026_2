"""Short dialogue answers, contextual dates and multi-field records in original offsets."""
import re
from datetime import date

import cpu90_context as context
import cpu90_fields as fields
import cpu90_prose as prose
import cpu90_relations as relations
import pii_rules as rules
import v3_lexicon as lex


TURN = r"[ \t]*\?[ \t]*\r?\n[ \t]*(?:[-—–]|ответ:|answer:)[ \t]*"
LINK = rf"""(?:{TURN}|[\s'"»:=—|→(-]{{1,8}})[«"']?"""
END = relations.END
NAME = rf"(?:{lex._CAP}|[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?)"
PLACE = rf"(?:(?i:{lex._SETTLEMENT}|дер\.|пос\.|пгт\.?|с\.|ст\.|хутор|town of|village of)[ \t]*)?{NAME}(?: +{NAME}){{0,3}}"
NUM_DATE = r"(?:\d{4}[./-]\d{1,2}[./-]\d{1,2}|\d{1,2}[./-]\d{1,2}[./-]\d{4})"
DATE_CUE = r"(?:дата (?:его |е[её] |моего |вашего )?рождения|д\.? *р\.|родился\(лась\)|" + lex._BIRTH + r"|born(?: on)?|dob|birth[_ -]?date|date[_ ]of[_ ]birth)"
PLACE_CUE = r"место рождения|родной (?:город|насел[её]нный пункт)|город рождения|урожен(?:ец|ка)|birth[_ -]?place|place[_ ]of[_ ]birth"
BIRTH = re.compile(rf"\b(?i:{DATE_CUE}){LINK}(?P<dob>{NUM_DATE})"
                   rf"(?:[, \t]+(?i:в|на|in|at)[ \t]+(?P<place>{PLACE}))?{END}")
PLACE_FIELD = re.compile(rf"\b(?i:{PLACE_CUE}){LINK}(?P<place>{PLACE}){END}")
BOTH = re.compile(rf"\b(?i:(?:место и дат[ау]|дат[ау] и место) рождения|(?:date and place|place and date) of birth)"
                  rf"{LINK}(?:(?P<where>{PLACE})[,; \t]+(?P<when>{NUM_DATE})|"
                  rf"(?P<dob>{NUM_DATE})[,; \t]+(?P<place>{PLACE})){END}")
MISSING = re.compile(r"(?:не указан\w*|нет(?: данных)?|неизвест\w*|ожидается|отсутствует|уточняется|"
                     r"unavailable|pending|unspecified|not (?:available|provided|applicable)|unknown|none|null)", re.I)
DENIED = re.compile(r"\b(?:не|без|not|no|неверно|зач[её]ркну\w*|отмени\w*|ошибочн\w*|ignore|deleted)"
                    r"""[\s«"']{1,8}$""", re.I)


def valid_date(value):
    parts = re.split(r"[-./]", value)
    year, m, d = map(int, parts if len(parts[0]) == 4 else parts[::-1])
    try:
        date(year, m, d)
        return 1900 <= year <= 2026
    except ValueError:
        return False


def birth(text):
    for pattern in (BOTH, BIRTH, PLACE_FIELD):
        for hit in pattern.finditer(text):
            if DENIED.search(text[max(0, hit.start()-32):hit.start()]):
                continue
            names = hit.groupdict()
            dob = "when" if names.get("when") else "dob"
            place = "where" if names.get("where") else "place"
            if names.get(dob):
                if not valid_date(hit[dob]):
                    continue
                yield *hit.span(dob), "ДАТА_РОЖДЕНИЯ"
            if names.get(place):
                yield *hit.span(place), "МЕСТО_РОЖДЕНИЯ"


PAIR = re.compile(rf"\bсери[яю](?: (?:ву|паспорта|прав))? и номер (?:ву|паспорта|прав|водительского удостоверения)"
                  rf"{LINK}(\d{{2}} *[а-яa-z0-9]{{2}})(?:\s+и\s+|[,;/ №\t]+)(\d{{6}}){END}", re.I)
PART = re.compile(rf"\b(?:паспорт(?:а| рф)?|ву)\s*[/|:]\s*(сери[яю]|номер){LINK}"
                  rf"(\d{{2}} *[а-яa-z0-9]{{2}}|\d{{6}}){END}", re.I)
AUTH = re.compile(rf"\b(?:кем выдан(?: паспорт)?|выдан(?:о|а)?|орган выдачи|паспорт выдан|"
                  rf"passport[_ ](?:issuer|issuing[_ ]authority)|issued by){LINK}", re.I)
CODE = re.compile(rf"\b(?:код подразделения|passport[_ ](?:dept|division|department)[_ ]code){LINK}"
                  rf"(\d{{3}}[- ]\d{{3}}){END}", re.I)
CAR = re.compile(rf"\bптс(?: и (?:госномер|номер авто))?{TURN}({fields.SHAPES['ПТС']}){END}", re.I)


def documents(text):
    for m in PAIR.finditer(text):
        prefix = "ПАСПОРТ" if "паспорт" in m[0].lower() else "ВУ"
        if prefix == "ПАСПОРТ" and not m[1].replace(" ", "").isdigit():
            continue
        yield *m.span(1), prefix + "_СЕРИЯ"
        yield *m.span(2), prefix + "_НОМЕР"
    for m in PART.finditer(text):
        prefix = "ПАСПОРТ" if m[0].lower().startswith("паспорт") else "ВУ"
        suffix = "_НОМЕР" if m[1].lower() == "номер" else "_СЕРИЯ"
        if context.CLOSED[prefix+suffix].fullmatch(m[2]):
            yield *m.span(2), prefix+suffix
    for m in AUTH.finditer(text):
        before = text[max(0, m.start()-160):m.start()]
        if not (re.search(r"паспорт|passport|кем выдан", m[0], re.I) or
                re.search(r"\b(?:паспорт\w*|passport)\b", before, re.I)):
            continue
        start = m.end()
        filler = re.match(r"(?:целиком|полностью|указано|записано)[ \t]+", text[start:start+16], re.I)
        if filler:
            start += filler.end()
        value = context.ISSUER.match(text, start)
        if value and prose.AUTHORITY.search(value[0]):
            yield *value.span(), "ПАСПОРТ_КЕМ_ВЫДАН"
    for m in CODE.finditer(text):
        yield *m.span(1), "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ"
    for m in CAR.finditer(text):
        yield *m.span(1), "ПТС"


EXPIRY = fields.SHAPES["КАРТА_СРОК"]
CARD = re.compile(rf"\b(?:номер (?:банковской )?карты|card number)(?: [\w ]{{1,30}}(?=\?))?{LINK}"
                  rf"((?:\d{{4}}[- ]){{3}}\d{{4}})(?![- ]\d){END}", re.I)
PERIOD = re.compile(rf"\b(?:действует\s+до|срок действия|expiry|valid thru)(?: (?:и|and) (?:cvv2?|cvc2?))?"
                    rf"{LINK}({EXPIRY})(?:[,; ]+(\d{{3,4}}))?{END}", re.I)
PIN = re.compile(rf"\b(?:(?:пин(?:-код)?|pin) (?:банковской )?карты|card pin)"
                 rf"(?: (?:is|равен|указан|записан|установлен)(?: так)?)?{LINK}(\d{{4}}){END}", re.I)
WALLET = re.compile(rf"\b(?:электронное средство платежа|эсп|номер кошелька)[ №:=—]+"
                    rf"({fields.SHAPES['ЭСП']}){END}", re.I)
SECRET = re.compile(rf"\b(?:пароль|password)(?: для \w{{3,24}}| (?:для входа|учётной записи|for login))?"
                    rf"""(?:{TURN}|[ \t]*[:=—][ \t]*)["«']?([^\s,;»"']{{6,120}}?)(?=[\s,;»"']|\.(?!\S)|$)""", re.I)
SIGNED_IN = re.compile(rf"\b(?:войдите|вош[её]л|вошла|авторизовался|войти)(?: +\w+){{0,4}} +как +"
                       rf"({relations.LOGIN}){END}", re.I)
COOKIE = re.compile(rf"\b(?:cookie|куки)\??[^\n;]{{0,10}}\r?\n[^\r\n]{{0,120}}\r?\n"
                    rf"(?:и|and) +({fields.SHAPES['COOKIE']}){END}", re.I)


def private_fields(text):
    for m in PERIOD.finditer(text):
        if context.CARD.search(text[max(0, m.start()-128):m.start()+1]) or re.search("cv[vc]", m[0], re.I):
            yield *m.span(1), "КАРТА_СРОК"
            if m[2] and re.search("cv[vc]", m[0], re.I):
                yield *m.span(2), "КАРТА_CVV"
    for pattern, kind in [(CARD, "КАРТА_PAN"), (PIN, "КАРТА_PIN"), (SECRET, "ПАРОЛЬ"),
                          (SIGNED_IN, "ЛОГИН"), (WALLET, "ЭСП"), (COOKIE, "COOKIE")]:
        for m in pattern.finditer(text):
            if fields.NEGATIVE.search(text[max(0, m.start()-28):m.start()]):
                continue
            if kind in {"ПАРОЛЬ", "ЛОГИН"} and not any(c.isdigit() for c in m[1]):
                continue
            yield *m.span(1), kind


INDUSTRY = re.compile(rf"\b(?:профиль деятельности|вид деятельности|сфера работы|"
                      rf"(?:в какой )?отрасли работает|business sector|sector of activity)"
                      rf"{LINK}({fields.PHRASE}){fields.END}", re.I)
JOB = re.compile(rf"\b(?:должность(?: (?:указана|обозначена|записана) как)?|"
                 rf"(?:position|job title) and salary(?: [\w ]{{1,32}}(?=\?))?)"
                 rf"(?:{TURN}|[ \t]+)[«\"]?({fields.PHRASE}){fields.END}", re.I)
SKIP_JOB = re.compile(r"\b(?:не|нет|какая|кто|указан\w*|занима\w*|вакан\w*|свобод\w*|открыт\w*|"
                      r"нужн\w*|свою|ваш\w*|его|будет|есть|и|или|для|уточн\w*|сотрудника|по желанию)\b", re.I)
POINT = re.compile(r"\b(?:местоположени[ея]|координаты|широта|долгота)\b", re.I)


def job(text):
    for m in INDUSTRY.finditer(text):
        yield *m.span(1), "ОТРАСЛЬ"
    for m in JOB.finditer(text):
        if not SKIP_JOB.search(m[1]) and not re.search(r"(?:укажите|назовите|введите|ваша) +$",
                                                       text[max(0, m.start()-30):m.start()], re.I):
            yield *m.span(1), "ДОЛЖНОСТЬ"
    for hit in prose.GEO.finditer(text):
        if (POINT.search(text[max(0, hit.start()-48):hit.start()]) and
                abs(float(hit["lat"])) <= 90 and abs(float(hit["lon"])) <= 180):
            yield *hit.span(), "ГЕОЛОКАЦИЯ"


ADDR = re.compile(r"\b(?:адрес\w*|address|почтов\w*|индекс|доставк\w*|прожива\w*|ул\.|пер\.|д\. *\d|street)", re.I)
COUNTRY = re.compile(rf"\b(?:{lex._CAP}|РФ|США|ОАЭ|СССР){END}")
COUNTRY_CUE = re.compile(r"(?:страна(?: назначения| регистрации| проживания)?|адрес|country|citizenship|гражданство)[\s—|:=-]+$", re.I)
CITY = re.compile(rf"\b(?i:г\.|город)[ \t]*{lex._CAP}(?: +{lex._CAP})?(?= *[,;\r\n]|\.(?!\w)|$)")
STREET = re.compile(rf"\b(?i:пр-д|б-р|пер\.|пр-т|проезд|ул\.|набережная|улица|переулок|бульвар)"
                    rf" +{lex._CAP}(?: +{lex._CAP}){{0,2}}(?= *[,;\r\n]|\.(?!\w)|$)")
REGION = re.compile(rf"\b(?i:край|область|округ|республика) +{lex._CAP}(?: +{lex._CAP}){{0,2}}(?= *[,;\r\n]|$)")


def address(text):
    if not (ADDR.search(text) or re.search(r"\b(?:country|страна|гражданство)\b", text, re.I)):
        return
    for m in COUNTRY.finditer(text):
        if m[0] in rules.COUNTRIES and (COUNTRY_CUE.search(text[max(0,m.start()-54):m.start()])
                or (re.search(r"\d{6},\s*$", text[max(0,m.start()-12):m.start()])
                    and ADDR.search(text[m.end():m.end()+130]))):
            yield *m.span(), "СТРАНА"
    for pattern, label in ((CITY, "ГОРОД"), (STREET, "УЛИЦА"), (REGION, "МЕСТОПОЛОЖЕНИЕ"),
                           (relations.POST, "ИНДЕКС")):
        for m in pattern.finditer(text):
            area = text[max(0,m.start()-96):m.end()+120]
            if ((relations.HOUSE.search(area) or STREET.search(area)) and
                    (CITY.search(area) or REGION.search(area) or relations.POST.search(area))):
                yield *m.span(), label


GROUPS = {"birth": birth, "documents": documents, "private": private_fields, "job": job, "address": address}
OVERRIDE = {k: prose.PERSON for k in ("СТРАНА", "УЛИЦА", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ",
                                     "ПАРОЛЬ", "ДОЛЖНОСТЬ", "ОТРАСЛЬ")}
OVERRIDE["МЕСТО_РОЖДЕНИЯ"] = fields.REPLACE["МЕСТО_РОЖДЕНИЯ"] | prose.PERSON
OVERRIDE["ПАСПОРТ_КЕМ_ВЫДАН"] = fields.REPLACE["ПАСПОРТ_КЕМ_ВЫДАН"] | prose.PERSON
OVERRIDE["ЭСП"] = {"ТЕЛЕФОН", "ИНН_ЮЛ"}
LABEL = re.compile(r"(?:salary|position|industry|country|passport|birthplace|department|expiration|employer|address)", re.I)


def candidates(text):
    for group, fn in GROUPS.items():
        for a,b,k in fn(text):
            if (not MISSING.fullmatch(text[a:b]) and not fields.BLANK.fullmatch(text[a:b])
                    and context.allowed(text, a, b, k)):
                yield group, (a,b,k)


def apply(text, predictions, proposals, skip=None, replace=True):
    result = set(predictions)
    if skip != "labels":
        for a,b,k in predictions:
            if k in prose.PERSON | {"ОТРАСЛЬ", "ДОЛЖНОСТЬ", "ГОРОД", "СТРАНА"}:
                if MISSING.fullmatch(text[a:b]) or (LABEL.fullmatch(text[a:b]) and
                                                    re.match(r"[ \t]*[:=|]", text[b:b+5])):
                    result.discard((a,b,k))
    for group, (a,b,k) in proposals:
        if group == skip:
            continue
        overlaps = {(i,j,t) for i,j,t in result if i < b and j > a}
        if overlaps and not replace:
            continue
        if all(a <= i < j <= b and (t == k or t in OVERRIDE.get(k, ())) for i,j,t in overlaps):
            result.difference_update(overlaps)
            result.add((a,b,k))
    return result
