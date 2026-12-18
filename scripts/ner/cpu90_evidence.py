"""Distinguish typed identifiers from commerce, inventory and measurement fields."""
import re

import cpu90_fields as fields
import cpu90_scope as scope
import cpu90_typography as ty


# Anchor to the immediate label. Another label between the cue and the value
# (e.g. "order 51, INN ...") must break the association.
def prefix(cue, tail=""):
    return re.compile(
        rf"""\b(?:{cue})(?: +(?:is|was|равен|под номером|номер|id|number|no\.?|ref\.?))?"""
        rf"""[ \t:=#№"'»«—|-]{{1,10}}{tail}$""", re.I)


REFERENCE = prefix(
    r"заказ(?:а|у|ом|ов)?|штрих[ -]?код(?: товара| издания)?|код (?:товара|издания|партии|поставки|отгрузки)"
    r"|чек[ау]?|квитанци[яию]|рассылки|накладн(?:ая|ой|ую)|(?:номер|код) платежа|операци[яию]|номер акта"
    r"|номер (?:заявки|билета|возврата|отправления|брони)(?: билета| из почтовой квитанции)?"
    r"|(?:идентификатор|номер|код) (?:транзакции|партии|тиража|проекта|договора|сделки)"
    r"|order|barcode|receipt|(?:purchase|sales) order|invoice|shipment|batch|ticket|booking|consignment"
    r"|(?:payment|transaction|delivery|tracking|customer|order|booking) (?:ref(?:erence)?|code|id)"
    r"|transaction id|tracking|sku|арт(?:икул)?\.?|part number|serial number",
    r"(?:\d{2,4}-)?")
RECORDS = {"ИНН_ФЛ","ИНН_ЮЛ","ОГРН","БИК","СЧЕТ","РАСЧЕТНЫЙ_СЧЕТ","КОРР_СЧЕТ",
           "КАРТА_PAN","ЭСП","SWIFT","ПАСПОРТ_НОМЕР","ВУ_НОМЕР","ПТС","ТЕЛЕФОН"}
PART = prefix(r"артикул(?:ом|а)?|серийный номер (?:детали|изделия|оборудования|станка|насоса)"
              r"|(?:заводск\w+ )?маркировк\w* (?:детали|изделия|оборудования|станка|насоса)"
              r"|(?:machine|part|product|pump|device) (?:serial|id|number)|sku|part no\.?"
              r"|(?:в )?каталоге (?:под )?код(?:ом)?")
CLOCK = prefix(r"кадр(?:а|е)?|таймер(?:а|е)?|тайм[ -]?код|видеоредакторе|хронометр(?:а|е)?"
               r"|(?:frame|video|playback|elapsed) time|timestamp|time[ -]?code|stopwatch|timer")
MEASURE = prefix(r"мкм|мм|см|градус(?:ов|ы)?|пиксел(?:ях|ей|и)|px|pixels|mm|cm|temperature|температур[аы]")
EVENT = prefix(r"дат[ауые] (?:открытия|закрытия|проведения|платежа|составления|создания|регистрации)"
               r"(?: [а-яё-]+){0,2}|плат[её]ж (?:прош[её]л|поступил)|доставлен[ао]?|отгрузили"
               r"|(?:event|payment|creation|invoice|registration|closing|opening) date|goods received")
PACKAGE = prefix(r"(?:собрали|обновили|проверили|установили) пакет|software package|version number")


def unrelated(t, a, b, label):
    left = t[max(0,a-96):a]
    if label in RECORDS:
        return bool(REFERENCE.search(left))
    if label == "VIN":
        return bool(PART.search(left))
    if label == "MAC":
        return not re.search("[A-Fa-f]",t[a:b]) and bool(CLOCK.search(left))
    if label == "ГЕОЛОКАЦИЯ":
        return bool(MEASURE.search(left))
    if label == "ДАТА_РОЖДЕНИЯ":
        return bool(EVENT.search(left))
    if label == "IP":
        return bool(PACKAGE.search(left))
    return False


# Non-numeric account names must be tied to a sign-in action. Reject the
# local part of an email and require a digit or punctuation in short prose.
ACCOUNT = (
    ("ЛОГИН",scope.pattern(r"войти как|войдите как|заходи(?:те)? как|авторизуйтесь как|"
                          r"(?:log|sign) in as|login as|имя пользователя|user ?name",scope.LOGIN)),
    ("ЛОГИН",scope.pattern(r"use",scope.LOGIN,r"(?= +(?i:to (?:log|sign) in)\b)")),
    ("ТОКЕН",scope.pattern(r"ключ (?:доступа|api)(?: для \w{2,20})?|api[ -]?key|ключ для api|"
                          r"(?:access|bearer|auth|api) token",fields.SHAPES["ТОКЕН"])),
)


def account(t):
    for a,b,k in scope.anchored(t,ACCOUNT):
        value = t[a:b]
        if (t[b:b+1] != "@" and re.search(r"[a-zA-Z]",value)
                and re.search(r"[\d_.-]",value)):
            yield a,b,k


DIRECT = (
    ("ВУ_СЕРИЯ",scope.pattern(r"сери(?:ю|и|я) (?:ву|водительских прав|водительского удостоверения)",
                              r"\d{2} *[А-Яа-яёЁA-Za-z0-9]{2}")),
    ("ПТС",scope.pattern(r"э?птс|(?:vehicle title )?\(птс\)|электронный птс",r"\d{15}")),
    ("ЭСП",scope.pattern(r"(?:номер )?эсп (?:клиента|пользователя|получателя)",fields.SHAPES["ЭСП"])),
    ("КАРТА_CVV",scope.pattern(r"\((?:cvv2?|cvc2?)\)|card verification code",r"\d{3,4}")),
    ("КАРТА_PIN",scope.pattern(r"(?:пин(?:-код)?|pin) (?:для |от )(?:банковской )?карты",r"\d{4}")),
    ("КАРТА_PAN",scope.pattern(r"(?:credit |debit |payment )?card|банковская карта|карта",scope.PAN)),
)
SERVICE = re.compile(r"\b(?:скид\w*|бонус\w*|лояльности|клубн\w*|loyalty|gift|member|discount|reward)\b",re.I)


def direct(t):
    for a,b,k in scope.anchored(t,DIRECT):
        if k == "КАРТА_PIN" and re.search(r"\b(?:otp|sms|смс|одноразов\w*)\b", t[max(0,a-40):a],re.I):
            continue
        if k == "КАРТА_PAN":
            if SERVICE.search(t[max(0,a-35):a]) or len(t[a:b].split()) > 5:
                continue
        yield a,b,k


PLACE = rf"(?:(?:г\.|д\.|п\.|пос\.|с\.|село|деревня|пос[её]лок|город) +)?{scope.TOWN}"
LOCAL = (
    ("ИНДЕКС",scope.pattern(r"(?:почтовый )?индекс (?:для писем|для доставки|получателя|адресата)",r"\d{6}")),
    ("СТРАНА",scope.pattern(r"страна проживания(?: сейчас)?|country of residence",scope.TOWN,fields.END)),
    ("МЕСТО_РОЖДЕНИЯ",scope.pattern(r"место рождения|place of birth",PLACE,fields.END)),
    ("ОТРАСЛЬ",scope.pattern(r'отрасль[»"]? (?:стоит|указана|записана)',fields.PHRASE,r'(?=[»"])')),
)
STREET = re.compile(rf"(?<!\w)({scope.TOWN})(?=, +(?:ул\.|пер\.|просп\.|пр-т|наб\.|бул\.) +{scope.UPPER})")


def location(t):
    yield from scope.anchored(t,LOCAL)
    for m in STREET.finditer(t):
        before = t[max(0,m.start()-62):m.start()]
        if (re.search(r"\b(?:адрес\w*|достав\w*|отвез\w*|привез\w*|address|city)\b",before,re.I)
                and re.search(r"[:=—-] *$",before) and ty.eligible(t,m)):
            yield *m.span(1),"ГОРОД"


GROUPS = {"account": account, "direct": direct, "location": location}
OVERRIDE = {"ТОКЕН":{"ЛОГИН"}, "ПТС":{"ТЕЛЕФОН","КАРТА_PAN","ОГРН"},
            "КАРТА_PAN":{"ТЕЛЕФОН","РАСЧЕТНЫЙ_СЧЕТ","СЧЕТ","ИНН_ФЛ"},
            "ЭСП":{"ТЕЛЕФОН","ИНН_ФЛ","ИНН_ЮЛ"}, "ГОРОД":{"СТРАНА","УЛИЦА"},
            "МЕСТО_РОЖДЕНИЯ":{"ГОРОД","УЛИЦА","СТРАНА","ИМЯ","ФАМИЛИЯ"}}


def candidates(text):
    t = text.translate(ty.TRANSLATION)
    for group, fn in GROUPS.items():
        for span in fn(t):
            yield group,span


def apply(text, predictions, proposals, skip=None, replace=True):
    result = set(predictions)
    for group, (a,b,k) in proposals:
        if group == skip:
            continue
        conflicts = {(i,j,label) for i,j,label in result if i < b and j > a}
        if conflicts and not replace:
            continue
        if all(a <= i < j <= b and (label == k or label in OVERRIDE.get(k,()))
               for i,j,label in conflicts):
            result.difference_update(conflicts)
            result.add((a,b,k))
    if replace and skip != "labels":
        t = text.translate(ty.TRANSLATION)
        result = {s for s in result if not unrelated(t,*s)}
    return result
