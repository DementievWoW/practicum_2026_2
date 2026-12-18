"""Short-range dependencies in prose, form answers and adjacent turns."""
import re
from datetime import date

import cpu90_context as context
import cpu90_fields as fields
import pii_rules as rules
import v3_lexicon as lex


BIRTH = re.compile(
    rf"\b(?i:{lex._BIRTH}|дата рождения|число рождения)\s*[:—-]?\s*"
    rf"(?P<when>{lex._BIRTH_DATE}|\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}})"
    rf"(?:\s+(?i:в|на)\s+(?P<where>(?:(?i:{lex._SETTLEMENT})\s+)?{lex._CAP}(?:\s+{lex._CAP}){{0,2}}))?"
    r"(?=$|[\s,;.!?])")
GEO = re.compile(r"(?<![\w.])(?P<lat>[+-]?\d{1,2}\.\d{4,9})[ \t]*[,;][ \t]*"
                 r"(?P<lon>[+-]?\d{1,3}\.\d{4,9})(?!\w|\.\d)")
POINT = re.compile(r"\b(?:гео\w*|точк\w*|координат\w*|широт\w*|долгот\w*|место|маршрут\w*|gps|"
                   r"geo\w*|location|meeting|point|latitude|longitude|coordinates?|lat|lng|map)\b", re.I)
ACCOUNT = re.compile(r"\b(?:sign(?:ed)?[ -]in as|log(?:ged)?[ -](?:in|on) as|username is|"
                     r"логин(?: для входа)?|войти под (?:логином|именем))[\s:=—-]{1,6}", re.I)
SIGNED = re.compile(r"\b(?i:signed by|contact person|full name|my name is|applicant|customer name)"
                    r"[\s:=—-]{1,6}([A-Z][a-z]+(?:[-'][A-Z][a-z]+)?) +([A-Z][a-z]+(?:[-'][A-Z][a-z]+)?)"
                    r"(?=$|[\r\n,;.!?])")
DOC = re.compile(r"\b(?:(?P<passport>паспорт(?:а|е)?(?: рф)?|passport)(?! (?:тс|транспортного))"
                 r"|водительск\w+ (?:удостоверени\w+|прав\w*)|ву|driver'?s? licen[cs]e|driving licen[cs]e)\b", re.I)
PAIR = re.compile(r"\b(?:сери[яюи]|series)[\s:=№-]{1,6}(\d{2} *[a-zа-яё\d]{2})"
                  r"[\s,;]{1,6}(?:и |and )?(?:номер|number|№|no\.?|#)[\s:=№-]{0,5}(\d{6})(?!\w)", re.I)
DIVISION = re.compile(r"\b(?:код(?: подразделения)?|division code)[\s:—=-]{1,6}(\d{3}[- ]\d{3})(?!\d)", re.I)
ISSUED = re.compile(r"\b(?:кем выдан|выдан|issued by|орган выдачи)(?:[^.\r\n]{0,48}\?\s*[-—–])?[\s:—=-]{1,6}", re.I)
AUTHORITY = re.compile(r"\b(?:мвд|умвд|овд|фмс|уфмс|гу|му|отдел\w*|управлени\w*|department|ministry)\b", re.I)
CITY = re.compile(rf"(?<![\w-])(?i:{lex._CITY})[ \t]*{lex._CAP}(?: +{lex._CAP})?(?= *,)")
JOB_PREFIX = re.compile(r"\b(?:старш|младш|главн|ведущ|генеральн|финансов|коммерческ|техническ)"
                        r"(?:ий|ый|ой|ая|его|ого|ую|ей|ым|им)\s+$", re.I)
NEGATIVE_DATES = re.compile(r"(?:дат[аы] (?:[\w-]+ ){0,2}(?:занятия|встречи|сдачи|оплаты|заказа|"
                            r"доставки|начала|выдачи|сч[её]та|окончания)|срок действия|expiry date|"
                            r"order date|due date|invoice date|meeting date)[\s:=—-]{0,6}$", re.I)
LABEL_WORDS = {"password", "username", "authorization", "cookie", "token", "bearer",
               "логин", "пароль", "фамилия", "отчество", "город", "телефон", "почта"}
PERSON = {"ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО"}
REPLACE = {
    "ПАСПОРТ_КЕМ_ВЫДАН": fields.REPLACE["ПАСПОРТ_КЕМ_ВЫДАН"] | PERSON,
    "ГОРОД": fields.REPLACE["ГОРОД"],
    "МЕСТО_РОЖДЕНИЯ": fields.REPLACE["МЕСТО_РОЖДЕНИЯ"],
    "ВУ_НОМЕР": {"ИНДЕКС"}, "ПАСПОРТ_НОМЕР": {"ИНДЕКС"},
}


def proposals(text):
    for hit in BIRTH.finditer(text):
        if hit["day"]:
            try:
                date(int(hit["year"]), lex._MONTHS.index(hit["month"].lower()) + 1, int(hit["day"]))
            except ValueError:
                continue
        elif not rules._date_ok(hit["when"]):
            continue
        yield *hit.span("when"), "ДАТА_РОЖДЕНИЯ"
        if hit["where"]:
            yield *hit.span("where"), "МЕСТО_РОЖДЕНИЯ"
    for hit in CITY.finditer(text):
        after = text[hit.end():hit.end()+60].lstrip(", \r\n")
        if rules.STREET_FORWARD.match(after) or rules.STREET_REVERSE.match(after):
            yield *hit.span(), "ГОРОД"
    for hit in GEO.finditer(text):
        if (POINT.search(text[max(0, hit.start()-64):hit.start()]) and
                abs(float(hit["lat"])) <= 90 and abs(float(hit["lon"])) <= 180):
            yield *hit.span(), "ГЕОЛОКАЦИЯ"
    for cue in ACCOUNT.finditer(text):
        value = rules.LOGIN.match(text, cue.end())
        if value and "@" not in value[0] and 2 <= len(value[0]) <= 64 and not value[0].isalpha():
            yield *value.span(), "ЛОГИН"
    for hit in SIGNED.finditer(text):
        yield *hit.span(1), "ИМЯ"
        yield *hit.span(2), "ФАМИЛИЯ"
    for hit in PAIR.finditer(text):
        before = text[max(0, hit.start()-110):hit.start()]
        doc = next(reversed(list(DOC.finditer(before))), None)
        if not doc or re.search(r"\b(?:птс|полис|осаго|свидетельство|акт)\b", before[doc.end():], re.I):
            continue
        prefix = "ПАСПОРТ" if doc["passport"] else "ВУ"
        if prefix == "ПАСПОРТ" and not hit[1].replace(" ", "").isdigit():
            continue
        yield *hit.span(1), prefix + "_СЕРИЯ"
        yield *hit.span(2), prefix + "_НОМЕР"
        if prefix != "ПАСПОРТ":
            continue
        end = min(len(text), hit.end()+240)
        boundary = DOC.search(text, hit.end(), end)
        if boundary:
            end = boundary.start()
        code = DIVISION.search(text, hit.end(), end)
        if code:
            yield *code.span(1), "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ"
        issue = ISSUED.search(text, hit.end(), end)
        if issue:
            value = context.ISSUER.match(text, issue.end())
            if value and value.end() <= end and AUTHORITY.search(value[0]):
                yield *value.span(), "ПАСПОРТ_КЕМ_ВЫДАН"


def extend(text, predictions):
    result = set(predictions)
    for span in sorted(predictions):
        a, b, label = span
        before = text[max(0, a-60):a]
        if label == "ДАТА_РОЖДЕНИЯ" and NEGATIVE_DATES.search(before):
            result.discard(span)
        if label in PERSON | {"ТОКЕН"} and text[a:b].lower() in LABEL_WORDS:
            if re.match(r"\s*[:=]", text[b:b+5]) or label in PERSON:
                result.discard(span)
        if label == "ЗАРПЛАТА":
            amount = re.search(r"(?<!\d)(?:\d{1,3}[ \u00a0]){1,3}$", before)
            if amount and re.match(r"\d{3}(?!\d)", text[a:b]):
                start = a - len(amount[0])
                if (rules.SALARY.fullmatch(text[start:b]) and
                        not any(x < a and y > start for x, y, _ in result)):
                    result.add((start, b, label))
                    result.discard(span)
        if label == "ДОЛЖНОСТЬ":
            prefix = JOB_PREFIX.search(before)
            if prefix and not any(x < a and y > a - len(prefix[0]) for x, y, _ in result):
                result.add((a - len(prefix[0]), b, label))
                result.discard(span)
    for a, b, label in proposals(text):
        conflicts = {(x, y, k) for x, y, k in result if x < b and y > a}
        if all(a <= x < y <= b and (k == label or k in REPLACE.get(label, ()))
               for x, y, k in conflicts):
            result.difference_update(conflicts)
            result.add((a, b, label))
    return result
