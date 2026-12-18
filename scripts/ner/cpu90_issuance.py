"""Resolve explicit passport, driver licence and birth-date fields."""
import datetime
import re

import cpu90_pairs as pairs
import cpu90_typography as ty


PASSPORT = r"(?:внутренний паспорт|паспорт(?:а|е)?(?: рф)?|(?:russian |domestic )?passport)"
DRIVER = (r"(?:в/?у|водительск\w* (?:удостоверени\w*|прав\w*)|"
          r"(?:driving|driver'?s?) licen[cs]e)")
BRIDGE = (r"""[»"')]*\s*(?:(?:напечатано|указано|записано|стоит|is|reads|was)\s+)?"""
          r"""(?:[:=|—-]\s*)?[«"'\[]?""")
NUMBER = r"\d{3} ?\d{3}"
SERIES_NUMBER = re.compile(
    rf"\b(?:(?P<passport>{PASSPORT})|(?P<driver>{DRIVER})|(?P<short>внутренний)){BRIDGE}"
    rf"(?P<series>\d{{2}}[ -]?(?:\d{{2}}|[а-яёa-z]{{2}}))"
    rf"(?: +|\s*[,/№#-]\s*)(?:(?:номер|number|no\.?|№)\s*)?"
    rf"(?P<number>{NUMBER}){ty.END}", re.I)
PTS = re.compile(
    rf"\b(?:э?птс|vehicle title(?: \(птс\))?|паспорт транспортного средства)"
    rf"(?:\)? +(?:номер|number|no\.?))?{BRIDGE}"
    rf"(?P<value>\d{{2}} *[а-яёa-z]{{2}} *\d{{6}}|\d{{15}}){ty.END}", re.I)

BIRTH = re.compile(
    rf"\b(?:род\.|родил(?:ся|ась)|дата рождения|д[./]р\.?|date of birth|birth date|born|dob)"
    rf"{BRIDGE}(?P<value>\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}}|"
    rf"\d{{1,2}} +(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря) +\d{{4}}){ty.END}", re.I)
MONTHS = 'января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split()
GENERIC_DATE = re.compile(r"\b(?:дата|date)[\s:—=-]{1,6}$", re.I)
COMMERCE = re.compile(r"\b(?:квитанци\w*|чек\w*|плат[её]ж\w*|перевод\w*|заявк\w*|заказ\w*|"
                      r"invoice|receipt|payment|order|transaction|booking)\b", re.I)
PERSONAL = re.compile(r"\b(?:паспорт\w*|passport|рождени\w*|родил\w*|birth|born)\b", re.I)

ISSUER = re.compile(
    rf"\b(?:орган выдачи (?:внутреннего )?паспорта|кем выдан паспорт|паспорт(?: рф)? выдан|"
    rf"passport (?:issuer|issuing authority|issued by)|issuing authority on the passport|кем выдан)"
    rf"[»\"']?(?: +(?:i see|указано|записано|is|was))?{BRIDGE}", re.I)
AGENCY = re.compile(r"\b(?:отдел\w*|управлени\w*|министерств\w*|(?:у|гу|о)?(?:мвд|фмс)|овд|"
                    r"passport office|department|ministry)\b", re.I)
CODE = re.compile(rf"\b(?:код (?:органа(?: выдачи)?|подразделения)|issuing unit code|issuing authority code)"
                  rf"{BRIDGE}(?P<value>\d{{3}}[- ]\d{{3}}){ty.END}", re.I)
ISSUER_STOP = re.compile(r"""[\r\n,;|»"')!?]|(?<!\bг)(?<!\bул)(?<!\bотд)\.(?!\w)|"""
                         r"\b(?:код (?:органа|подразделения)|дата выдачи|номер паспорта|issuing unit code)\b", re.I)


def valid_date(value):
    parts = re.split(r"[./ -]+", value.lower())
    if len(parts[0]) == 4:
        year, month, day = parts
    else:
        day, month, year = parts
    if month in MONTHS:
        month = MONTHS.index(month) + 1
    try:
        datetime.date(int(year), int(month), int(day))
        return True
    except ValueError:
        return False


def candidates(t):
    for m in SERIES_NUMBER.finditer(t):
        if not ty.eligible(t, m):
            continue
        if m['short'] and pairs.document_kind(t, m.start()) != 'ПАСПОРТ':
            continue
        kind = 'ВУ' if m['driver'] else 'ПАСПОРТ'
        if kind == 'ПАСПОРТ' and not m['series'][-2:].isdigit():
            continue
        if m['passport'] and pairs.DOC.match(t, m.start()) and not pairs.DOC.match(t, m.start()).lastgroup:
            continue
        yield *m.span('series'), kind + '_СЕРИЯ'
        yield *m.span('number'), kind + '_НОМЕР'
    for m in PTS.finditer(t):
        if ty.eligible(t, m):
            yield *m.span('value'), 'ПТС'
    for m in BIRTH.finditer(t):
        if ty.eligible(t, m) and valid_date(m['value']):
            yield *m.span('value'), 'ДАТА_РОЖДЕНИЯ'
    for m in ISSUER.finditer(t):
        if not ty.eligible(t, m):
            continue
        if 'кем выдан' == m[0].strip(' -=—:»"').lower() and pairs.document_kind(t, m.start()) != 'ПАСПОРТ':
            continue
        tail = t[m.end():m.end()+180]
        stop = ISSUER_STOP.search(tail)
        value = tail[:stop.start() if stop else len(tail)].rstrip(' -:')
        if 2 <= len(value.split()) <= 16 and AGENCY.search(value) and re.fullmatch(r"[\w .-]+", value):
            yield m.end(), m.end()+len(value), 'ПАСПОРТ_КЕМ_ВЫДАН'
    for m in CODE.finditer(t):
        if ty.eligible(t, m) and (pairs.document_kind(t, m.start()) == 'ПАСПОРТ' or
                                  m[0].lower().startswith('код подразделения')):
            yield *m.span('value'), 'ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ'


OVERRIDE = {
    'ПАСПОРТ_СЕРИЯ': {'КАРТА_PIN'}, 'ВУ_СЕРИЯ': {'КАРТА_PIN'},
    'ПАСПОРТ_НОМЕР': {'ИНДЕКС', 'ДОМ_КВАРТИРА'}, 'ВУ_НОМЕР': {'ИНДЕКС', 'ДОМ_КВАРТИРА'},
    'ПТС': {'ИНДЕКС', 'ПАСПОРТ_СЕРИЯ', 'ПАСПОРТ_НОМЕР', 'ВУ_СЕРИЯ', 'ВУ_НОМЕР', 'ТЕЛЕФОН', 'КАРТА_PAN', 'ОГРН'},
    'ПАСПОРТ_КЕМ_ВЫДАН': {'ОРГАНИЗАЦИЯ', 'ГОРОД', 'МЕСТОПОЛОЖЕНИЕ', 'ИМЯ', 'ФАМИЛИЯ', 'УЛИЦА'},
    'ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ': {'ИНДЕКС'}, 'ДАТА_РОЖДЕНИЯ': {'ДОМ_КВАРТИРА'},
}


def extend(text, predictions):
    t = text.translate(ty.TRANSLATION)
    result = set(predictions)
    for a, b, label in tuple(result):
        if label == 'ДАТА_РОЖДЕНИЯ' and GENERIC_DATE.search(t[max(0, a-30):a]):
            near = t[max(0, a-130):b+90]
            if COMMERCE.search(near) and not PERSONAL.search(near):
                result.remove((a, b, label))
    for a, b, label in candidates(t):
        overlaps = {s for s in result if s[0] < b and s[1] > a}
        if all(a <= i < j <= b and (kind == label or kind in OVERRIDE.get(label, ()))
               for i, j, kind in overlaps):
            result.difference_update(overlaps)
            result.add((a, b, label))
    return result
