"""Resolve structured fields and disambiguate dates, software versions and access roles."""
import re

import cpu90_answers as answers
import cpu90_context as context
import cpu90_fields as fields
import cpu90_prose as prose
import cpu90_records as records
import cpu90_typography as ty
import pii_rules as rules


NEGATIVE = {
    "ДАТА_РОЖДЕНИЯ": re.compile(
        r"\b(?:дат[аыу] (?:поверки|проверки|выпуска|пуска|поставки|доставки|начала|окончания|выдачи|отгрузки|оплаты|заказа)"
        r"|срок (?:годности|выполнения)|(?:delivery|issue|start|end|release|order|inspection) date)"
        r"(?: +[а-яa-z-]+){0,2}[\s:=—-]{1,6}$",re.I),
    "IP": re.compile(
        r"\b(?:верси[ияю]|сборка|релиз|firmware|build|release|version|ver\.?)(?: +(?:прошивки|по|"
        r"приложения|ядра|драйвера|модуля|version|firmware|build|number|no\.?|software))?"
        r"""[ \t:=#"'№-]{0,6}v?$""",re.I),
    "ДОЛЖНОСТЬ": re.compile(
        r"\b(?:(?:permission|access|user|security|system|rbac) role|роль (?:доступа|пользователя|в системе))"
        r"""[\s"':=|-]{1,8}$""", re.I),
}
CANCELLED = re.compile(r"\b(?:не|нет|без|no|not|never|wrong|тестовое название|пример|код ошибки|название поля|"
                       r"""пропущен\w*|вычеркну\w*|зач[её]ркну\w*)[\s«"']{1,8}$""", re.I)
END = ty.END
GAP = r"""[»"']?(?:[ \t]*(?:[:=→—|?-]|\r?\n)[ \t]*|[ \t]+)[«"']?"""
TURN = r"[ \t]*\?[ \t]*\r?\n[ \t]*(?:[-—]|ответ:|answer:)[ \t]*"
CONNECT = rf"(?:{TURN}|{GAP})"
PAN = r"\d(?:[- ]?\d){12,18}"
UPPER = r"[А-ЯЁA-Z][а-яёa-z]+(?:-[А-ЯЁA-Z]?[а-яёa-z]+)?"
TOWN = rf"{UPPER}(?: +{UPPER}){{0,2}}"
ISSUE = re.compile(
    rf"\b(?:какой орган выдал (?:вам )?паспорт|паспорт (?:рф )?какой орган выдал|"
    rf"кем (?:был )?выдан (?:ваш )?паспорт|who issued (?:the |your )?passport){TURN}", re.I)
DOC = re.compile(
    rf"\b(?:(?P<passport>паспорт(?:а|е)?(?: рф)?|passport)|{records.DRIVER}|водительском удостоверении)"
    rf"[, ]{{1,4}}(?:сери[яю]|series)(?: и номер| and number)?{CONNECT}"
    rf"(\d{{2}}[ -]?[а-яёa-z\d]{{2}})[\s,;№#/]{{1,8}}(?:(?:и |and )?(?:номер|number){GAP})?(\d{{6}}){END}",re.I)
CODE = re.compile(rf"\b(?:код (?:органа|отделения|выдавшего органа)|(?:sub)?division code){CONNECT}"
                  rf"(\d{{3}}[- ]\d{{3}}){END}",re.I)


def pattern(cue, expr, end=END):
    return re.compile(rf"(?<![\w-])(?i:{cue}){CONNECT}(?P<value>{expr}){end}")


def anchored(text, mapping):
    for k,p in mapping:
        for m in p.finditer(text):
            v = m["value"]
            if (not CANCELLED.search(text[max(0,m.start()-36):m.start()])
                    and not fields.BLANK.fullmatch(v) and not answers.MISSING.fullmatch(v)
                    and context.allowed(text,*m.span("value"),k)):
                yield *m.span("value"),k


DOCUMENTS = (
    ("ПАСПОРТ_НОМЕР", pattern(r"passport number \(r[fF]\)|номер паспорта(?: рф)?",r"\d{6}")),
    ("ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ",pattern(r"(?:passport )?subdivision code|код подразделения",r"\d{3}[- ]\d{3}")),
    ("ВУ_СЕРИЯ",pattern(r"licen[cs]e series|серия (?:водительских прав|ву)",r"\d{2} *[А-Яа-яёЁA-Za-z0-9]{2}")),
    ("ВУ_НОМЕР",pattern(r"licen[cs]e number|номер (?:водительских прав|ву)",r"\d{6}")),
    ("ПТС",pattern(r"птс(?: какой)?|(?:vehicle title )?\(птс\)|pts|vehicle title",
                     rf"(?i:{fields.SHAPES['ПТС']})")),
    ("ОСАГО",pattern(r"(?:полис )?осаго|osago(?: policy)?",rf"(?i:{fields.SHAPES['ОСАГО']})")),
)


def documents(t, cues):
    yield from anchored(cues,DOCUMENTS)
    for m in DOC.finditer(cues):
        if not ty.eligible(cues,m) or (m["passport"] and re.search(r"[^\d -]",m[2])):
            continue
        k = "ПАСПОРТ" if m["passport"] else "ВУ"
        yield *m.span(2),k+"_СЕРИЯ"
        yield *m.span(3),k+"_НОМЕР"
    for m in ISSUE.finditer(t):
        value = context.ISSUER.match(t,m.end())
        if value and ty.AUTHORITY.search(value[0]):
            yield *value.span(),"ПАСПОРТ_КЕМ_ВЫДАН"
    for m in CODE.finditer(cues):
        if re.search(r"\b(?:паспорт\w*|мвд|фмс|passport|уфмс|умвд)\b",cues[max(0,m.start()-160):m.start()],re.I):
            yield *m.span(1),"ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ"


FINANCE = (
    ("ЭСП",pattern(r"(?:номер )?эсп|esp|electronic payment (?:instrument|id)(?: \(эсп\))?",
                   fields.SHAPES["ЭСП"])),
    ("КАРТА_PAN",pattern(r"номер (?:плат[её]жной |банковской )?карты|card number|pan",PAN)),
)
ACCOUNT_CARD = re.compile(rf"\b(?:номер|number){CONNECT}({PAN}){END}",re.I)
VALID = re.compile(rf"\b(?:срок(?: действия)?|expiry|valid thru) (?:и|and) (?:cvv2?|cvc2?)"
                   rf"{CONNECT}({ty.EXPIRY})[ \t/,;]+(\d{{3,4}}){END}",re.I)
BANK_CODE = re.compile(rf"\b[A-Z]{{6}}[A-Z0-9]{{2}}(?:[A-Z0-9]{{3}})?{END}")
EXP = re.compile(rf"\b(?:expiry|expiration date|valid thru|годна до|срок действия){CONNECT}({ty.EXPIRY}){END}",re.I)


def finance(t,cues):
    yield from anchored(cues,FINANCE)
    for m in ACCOUNT_CARD.finditer(cues):
        prefix = cues[max(0,m.start()-100):m.start()]
        if (ty.CARD_CUES.search(prefix) and ty.eligible(cues,m)
                and not re.search(r"\b(?:договор\w*|сч[её]т\w*|order|invoice|доставк\w*|заказ\w*)\b",prefix[-45:],re.I)):
            yield *m.span(1),"КАРТА_PAN"
    for m in VALID.finditer(t):
        if ty.eligible(t,m):
            yield *m.span(1),"КАРТА_СРОК"
            yield *m.span(2),"КАРТА_CVV"
    for m in BANK_CODE.finditer(t):
        prefix = t[max(0,m.start()-85):m.start()]
        if (any(c.isdigit() for c in m[0]) and
                re.search(r"\bswift\b[^.;!?\n]*(?:\?\s*\n[^.;!?\n]*)?$",prefix,re.I)):
            yield *m.span(),"SWIFT"
    for m in EXP.finditer(t):
        if ty.CARD_CUES.search(t[max(0,m.start()-130):m.end()+24]) and ty.eligible(t,m):
            yield *m.span(1),"КАРТА_СРОК"


PERSONAL = (
    ("ИМЯ",pattern(r"имя|first name|given name",UPPER,fields.END)),
    ("ОТЧЕСТВО",pattern(r"отчество|patronymic",UPPER,fields.END)),
    ("ФАМИЛИЯ",pattern(r"фамилия|surname|last name",UPPER,fields.END)),
    ("МЕСТО_РОЖДЕНИЯ",pattern(r"где (?:вы )?родились|где родил(?:ся|ась)|where were you born",answers.PLACE)),
    ("СТРАНА",pattern(r"гражданств[оеа]|citizenship|страна",TOWN,fields.END)),
    ("МЕСТОПОЛОЖЕНИЕ",pattern(r"регион|область|province|region",rf"{UPPER}(?: +[А-Яа-яЁё-]+){{1,2}}",fields.END)),
    ("ИНДЕКС",pattern(r"индекс|почтовый индекс|postal code",r"\d{6}")),
)
CITY = re.compile(rf"(?<!\w)(?:г\.|город) +{TOWN}{fields.END}")
STREET = re.compile(rf"(?<!\w)(?:просп\.|пр-т|ул\.|пер\.|бул\.|наб\.|пр-д) +{TOWN}{fields.END}")
BIRTH = re.compile(rf"\b(?i:дата рождения (?:заявителя|сотрудника|клиента)|дата рождения|date of birth|born on)"
                   rf"{CONNECT}({answers.NUM_DATE})(?:[ \t\r\n]+(?:в|in) +({answers.PLACE}))?{END}")
ROOTS = re.compile(rf"\b(?i:откуда (?:вы )?родом и когда родились|где и когда (?:вы )?родились)"
                   rf"{TURN}({answers.PLACE})[, ]+({answers.NUM_DATE}){END}")


def personal(t,cues):
    for a,b,k in anchored(cues,PERSONAL):
        if k in prose.PERSON and re.search(r"второе|middle|second",t[max(0,a-36):a],re.I):
            continue
        if k == "ИНДЕКС" and not re.search(r"(?:\||—|:|=|почтовый|postal|адрес|город)",t[max(0,a-50):a],re.I):
            continue
        if k == "СТРАНА" and re.match(r"^(?:Фамилия|Город|Телефон|Гражданство)$",t[a:b]):
            continue
        yield a,b,k
    for p,k in ((STREET,"УЛИЦА"),(CITY,"ГОРОД")):
        for m in p.finditer(t):
            area = t[max(0,m.start()-82):m.end()+75]
            if (answers.ADDR.search(area) or re.search(r"\b(?:улица|street|city|д\. *\d|кв\.)",area,re.I)):
                if not re.search(r"(?:родил\w*|рождени\w*|урожен\w*)[ \t:=в-]*$",t[max(0,m.start()-32):m.start()],re.I):
                    yield *m.span(),k
    for m in BIRTH.finditer(cues):
        if ty.eligible(cues,m) and answers.valid_date(m[1]):
            yield *m.span(1),"ДАТА_РОЖДЕНИЯ"
            if m[2]:
                yield *m.span(2),"МЕСТО_РОЖДЕНИЯ"
    for m in ROOTS.finditer(t):
        if answers.valid_date(m[2]):
            yield *m.span(1),"МЕСТО_РОЖДЕНИЯ"
            yield *m.span(2),"ДАТА_РОЖДЕНИЯ"


LOGIN = r"[a-zA-Z][\w.-]{1,61}[\w-]"
SECRET = r"""[^\s,;"»|\[\]]{5,120}?"""
AUTH = (
    ("ЛОГИН",pattern(r"логин|username|user id|login",LOGIN)),
    ("ПАРОЛЬ",pattern(r"пароль(?: для (?:\w+ )?входа)?|password",SECRET,
                      r"""(?=$|\.(?!\S)|[\s,;"»|])""")),
    ("ТОКЕН",pattern(r"токен(?: \w{2,18})? api|api token|access token",fields.SHAPES["ТОКЕН"])),
    ("COOKIE",pattern(r"cookie (?:\w{2,16} )?(?:сеанса|сессии)|session cookie",fields.SHAPES["COOKIE"])),
)
LOGIN_PAIR = re.compile(rf"\b(?:логин и пароль|(?:login|username) and password){CONNECT}"
                        rf"({LOGIN})[,; |]+({SECRET})(?=$|\.(?!\S)|[\s,;])",re.I)
TOKEN_PAIR = re.compile(rf"\b(?:токен и cookie|token and cookie){CONNECT}"
                        rf"({fields.SHAPES['ТОКЕН']})[.,; \t\r\n—-]+({fields.SHAPES['COOKIE']}){END}",re.I)


def access(t,cues):
    for a,b,k in anchored(t,AUTH):
        v=t[a:b]
        if k != "COOKIE" and (not any(c.isdigit() for c in v) or not any(c.isalpha() for c in v)):
            continue
        yield a,b,k
    for p,k,l in ((LOGIN_PAIR,"ЛОГИН","ПАРОЛЬ"),(TOKEN_PAIR,"ТОКЕН","COOKIE")):
        for m in p.finditer(t):
            if ty.eligible(t,m) and all(any(c.isdigit() for c in v) for v in m.groups()):
                yield *m.span(1),k
                yield *m.span(2),l


CURRENCY = ty.CURRENCY.replace("USD","GBP|USD")
AMOUNT = re.compile(rf"(?<![\w.,])(?:{CURRENCY} *{ty.NUM}|{ty.NUM} *{CURRENCY}) *{ty.PERIOD}{END}",re.I)
LEGAL = re.compile(r"""\b(?:АО|ООО|АНО|ПАО|ЗАО|ОАО) +(?:«[^»\n]{2,76}»|"[^"\n]{2,76}")""")
JOB = (
    ("ДОЛЖНОСТЬ",pattern(r"должность в штатном (?:листе|расписании)|должность и зарплата(?: сотрудника)?",fields.PHRASE,fields.END)),
    ("ОТРАСЛЬ",pattern(r"в какой отрасли(?: \w{1,24})?|отрасль деятельности",fields.PHRASE,fields.END)),
    ("ОТРАСЛЬ",pattern(r"(?:in|within) the",fields.PHRASE,r"(?= sector\b)")),
)


def job(t,cues):
    for a,b,k in anchored(t,JOB):
        if not records.STOP.match(t[a:b]) and not answers.SKIP_JOB.search(t[a:b]):
            yield a,b,k
    for m in AMOUNT.finditer(t):
        clause = re.split(r"[\n;!?]|\.(?=\s)",t[max(0,m.start()-90):m.start()])[-1]
        if ty.PAY.search(clause) and not ty.NOT_PAY.search(clause):
            yield *m.span(),"ЗАРПЛАТА"
    for m in LEGAL.finditer(t):
        if not rules.BANK_WORD.search(m[0]) and re.search(
                r"\b(?:company|organization|organisation|организация|юрлицо|компания|работодатель|employer)\b",
                cues[max(0,m.start()-64):m.start()], re.I):
            yield *m.span(),"ОРГАНИЗАЦИЯ"


GROUPS = {"documents":documents,"finance":finance,"personal":personal,"access":access,"job":job}
PEOPLE = prose.PERSON
OVERRIDE = {**ty.OVERRIDE,
            "ПТС":{"ПАСПОРТ_НОМЕР","ОГРН","КАРТА_CVV","КАРТА_PAN","ИНН_ЮЛ"},
            "ОСАГО":{"ИНН_ЮЛ","ТЕЛЕФОН"}, "ЭСП":{"ИНН_ЮЛ","ТЕЛЕФОН","КАРТА_CVV"},
            "SWIFT":PEOPLE|{"ИНДЕКС","ГОРОД"}, "ПАСПОРТ_НОМЕР":{"ВУ_НОМЕР","КАРТА_CVV","ИНДЕКС"},
            "ПАСПОРТ_КЕМ_ВЫДАН":PEOPLE|{"ГОРОД","ОРГАНИЗАЦИЯ","МЕСТОПОЛОЖЕНИЕ","СТРАНА"},
            "МЕСТОПОЛОЖЕНИЕ":PEOPLE|{"УЛИЦА","ГОРОД"}, "СТРАНА":PEOPLE|{"ГОРОД"},
            "УЛИЦА":PEOPLE, "ГОРОД":PEOPLE|{"ОРГАНИЗАЦИЯ"}, "ЛОГИН":PEOPLE|{"ПАРОЛЬ"},
            "КАРТА_PAN":ty.OVERRIDE["КАРТА_PAN"]|{"ДАТА_РОЖДЕНИЯ"},
            "ТОКЕН":ty.OVERRIDE["ТОКЕН"]|{"КОРР_СЧЕТ"}}


def candidates(text):
    t = text.translate(ty.TRANSLATION)
    cues = t.replace("_"," ")
    for group,func in GROUPS.items():
        for span in func(t,cues):
            yield group,span


def apply(text, predictions, proposals, skip=None, replace=True):
    result = set(predictions)
    if skip != "labels" and replace:
        for a,b,k in predictions:
            before = text[max(0,a-76):a].translate(ty.TRANSLATION)
            if k in NEGATIVE and NEGATIVE[k].search(before):
                result.remove((a,b,k))
            elif k == "ДОЛЖНОСТЬ" and re.search(
                    r"\b(?:оставит|передаст|получит|заполнит|направит|доставит)\b",text[a:b],re.I):
                result.remove((a,b,k))
    for group,(a,b,k) in proposals:
        if group == skip:
            continue
        conflicts = {(i,j,t) for i,j,t in result if i < b and j > a}
        if conflicts and not replace:
            continue
        def compatible(span):
            i,j,t = span
            if (t == k and i == a and j == b+1 and text[b:j] == "." and
                    (k == "ЛОГИН" or (k == "ЗАРПЛАТА" and text[a:b].endswith("месяц")))):
                return True
            return a <= i < j <= b and (t == k or t in OVERRIDE.get(k,()))
        if all(map(compatible,conflicts)):
            result.difference_update(conflicts)
            result.add((a,b,k))
    return result
