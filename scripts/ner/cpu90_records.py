"""Bind typed sequences to record-level cues and validate shapes on original substrings."""
import re

import cpu90_answers as answers
import cpu90_context as context
import cpu90_fields as fields
import cpu90_prose as prose
import cpu90_relations as relations
import pii_checks
import pii_rules as rules


# Only the cue view folds whitespace or underscores. Original offsets remain unchanged.
GAP = r"""(?:[ \t]*[?.:!]?[ \t]*\r?\n[ \t]*[—–-][ \t]*|[\s:№="»'|/–—-]{1,48})[«"']?"""
NEXT = r"""["»']?[\s,|;/]{1,8}(?:(?:и|and) +)?"""
END = relations.END
REJECT = re.compile(r"\b(?:не|нет|без|no|not|never|example|пример|код ошибки|название поля|"
                    r"демо|зач[её]ркну\w*|вычеркну\w*|отрицан\w*|игнориру\w*)[\s«\"']{1,8}$", re.I)


def pattern(cue, expr, end=END):
    return re.compile(rf"(?<![\w-])(?i:{cue}){GAP}(?P<value>{expr}){end}")


def eligible(t, m):
    return not REJECT.search(t[max(0, m.start()-36):m.start()])


def matches(text, ruleset):
    for k, regex in ruleset:
        for m in regex.finditer(text):
            val = m["value"]
            if (not eligible(text, m) or answers.MISSING.fullmatch(val)
                    or fields.BLANK.fullmatch(val) or not context.allowed(text, *m.span("value"), k)):
                continue
            yield *m.span("value"), k


PASSPORT = r"паспорт(?:а|е)?(?: рф)?|passport(?: rf)?|rf passport"
DRIVER = r"ву|прав[а]?|водительско(?:го удостоверения|е удостоверение)|driv(?:er'?s?|ing) licen[cs]e"
PAIR = re.compile(
    rf"\b(?:(?:сери[яюи](?: и номер)?|series(?: and number)?) +)?"
    rf"(?:(?P<passport>{PASSPORT})|{DRIVER})"
    rf"(?: +(?:сери[яюи]|series))?{GAP}(?:(?:сери[яюи]|series){GAP})?"
    rf"(?P<series>\d{{2}} *[а-яa-z0-9]{{2}})"
    rf"""["'»]?[\s,|;/№#-]{{1,8}}(?:(?:и|and) +)?(?:(?:номер|number|no\.?|№|#){GAP})?"""
    rf"(?P<number>\d{{6}}){END}", re.I)
ISSUE = re.compile(rf"\b(?:орган,? выдавший паспорт|паспорт (?:был )?выдан|кем выдан паспорт|"
                   rf"passport (?:authority|issuer|issuing authority)(?: and (?:sub)?division code)?)"
                   rf"{GAP}", re.I)
CODE = re.compile(r"[, \t:;]+(\d{3}[- ]\d{3})"+END)
DOCS = (
    ("ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", pattern(r"passport (?:subdivision|division|department|dept)(?: code)?", r"\d{3}[- ]\d{3}")),
    ("ПАСПОРТ_СЕРИЯ", pattern(rf"(?:{PASSPORT}) series|сери[яю] паспорта(?: рф)?", r"\d{2} *\d{2}")),
    ("ПАСПОРТ_НОМЕР", pattern(rf"(?:{PASSPORT}) number|номер паспорта(?: рф)?", r"\d{6}")),
    ("ВУ_НОМЕР", pattern(rf"(?:{DRIVER}) (?:number|номер)|номер (?:{DRIVER})", r"\d{6}")),
    ("ПТС", pattern(r"(?:э?птс|e?pts|vehicle title)(?:[ /][^,;:\n]{0,20}?номер)?", r"(?i:"+fields.SHAPES['ПТС']+")")),
    ("ОСАГО", pattern(r"(?:insurance )?(?:осаго|osago)(?: (?:записали|указали|внесли) как)?", r"(?i:"+fields.SHAPES['ОСАГО']+")")),
)
BOTH = re.compile(rf"\b(?i:дат[ау] и место рождения|date and place of birth){GAP}"
                  rf"({answers.NUM_DATE})[,; \t\r\n]+({answers.PLACE}){END}")
PLACE = pattern(r"мест[оа]\s+рождения|место его рождения|родн(?:ой город|ой насел[её]нный\s+пункт)|"
                r"родилась в|родился в|born where|where (?:was|were) \w+ born|place of birth|birth ?place", answers.PLACE)
BORN = re.compile(rf"\b(?i:(?:сведения|данные) о рождении|(?:дата|день) рождения|date of birth|dob|birth date)"
                  rf"{GAP}({answers.NUM_DATE})(?:[ \t,;\r\n]+(?i:место|город|place){GAP}({answers.PLACE}))?{END}")


def documents(text, cues):
    yield from matches(cues, DOCS)
    for m in PAIR.finditer(cues):
        if not eligible(text, m):
            continue
        if m["passport"] and not m["series"].replace(" ", "").isdigit():
            continue
        prefix = "ПАСПОРТ" if m["passport"] else "ВУ"
        yield *m.span("series"), prefix+"_СЕРИЯ"
        yield *m.span("number"), prefix+"_НОМЕР"
    for m in ISSUE.finditer(cues):
        value = context.ISSUER.match(text, m.end())
        if value and eligible(text, m) and prose.AUTHORITY.search(value[0]):
            yield *value.span(), "ПАСПОРТ_КЕМ_ВЫДАН"
            code = CODE.match(text, value.end())
            if code:
                yield *code.span(1), "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ"


def birth(text, cues):
    for m in PLACE.finditer(cues):
        if eligible(text, m) and not answers.MISSING.fullmatch(m["value"]):
            yield *m.span("value"), "МЕСТО_РОЖДЕНИЯ"
    for regex in (BOTH, BORN):
        for m in regex.finditer(cues):
            if eligible(text, m) and answers.valid_date(m[1]):
                yield *m.span(1), "ДАТА_РОЖДЕНИЯ"
                if m[2]:
                    yield *m.span(2), "МЕСТО_РОЖДЕНИЯ"


CARD = re.compile(r"\b(?:карт(?:а|ы|е|у|ой|очки|очный)|card|pan|cvv2?|cvc2?)\b", re.I)
MONEY = (
    ("КАРТА_CVV", pattern(r"(?:cvv2?|cvc2?)(?: (?:карты|code))?", r"\d{3,4}")),
    ("КАРТА_PIN", pattern(r"(?:пин(?:-код)?|pin)(?: (?:карты|code))?", r"\d{4}")),
    ("КАРТА_СРОК", pattern(r"срок (?:действия )?карты|expires?|expiry|valid thru", fields.SHAPES["КАРТА_СРОК"])),
    ("ЭСП", pattern(r"(?:номер )?(?:эсп|кошелька)(?: \([^()\n]{1,36}\))?", fields.SHAPES["ЭСП"])),
)
CARD_EXPIRY = re.compile(rf"\b(?:номер карты и срок(?: действия)?|card number and expir(?:y|ation))"
                         rf"{GAP}(\d(?:[- ]?\d){{12,18}}){NEXT}({answers.EXPIRY}){END}", re.I)
SWIFT = re.compile(rf"\b(?:бик|bik) (?:и|and) swift{GAP}\d{{9}}{NEXT}({fields.SHAPES['SWIFT']}){END}", re.I)


def finance(text, cues):
    for a,b,k in matches(cues, MONEY):
        if k.startswith("КАРТА") and not CARD.search(cues[max(0, a-110):a]):
            continue
        if k == "КАРТА_PIN" and re.search(r"\b(?:одноразов\w*|смс|otp|sms)\b", cues[max(0, a-32):a], re.I):
            continue
        yield a,b,k
    for m in CARD_EXPIRY.finditer(cues):
        if eligible(text, m):
            yield *m.span(1), "КАРТА_PAN"
            yield *m.span(2), "КАРТА_СРОК"
    for m in SWIFT.finditer(cues):
        if eligible(text, m):
            yield *m.span(1), "SWIFT"


# Keep value punctuation intact. Only anchored fields may include unusual punctuation.
SECRETS = (
    ("ЛОГИН", pattern(r"логин(?:ом|а)?|именем пользователя|имя пользователя|username|user id",
                      r"(?i:"+relations.LOGIN+")")),
    ("ПАРОЛЬ", pattern(r"парол(?:ь|ем|я)|password|pwd|passcode",
                       r"""[^\s,;"'«»|]{5,128}?""", r"""(?=$|[\s,;"'»|]|\.(?!\S))""")),
    ("ТОКЕН", pattern(r"(?:api )?(?:токен|token)(?: (?:сервиса|приложения|сеанса|доступа))?"
                      r"(?: [^\n;:=]{1,26}(?=[:=]))?", fields.SHAPES["ТОКЕН"])),
    ("COOKIE", pattern(r"(?:session )?cookie(?: for [a-z ]{3,20}(?=[:=]))?", fields.SHAPES["COOKIE"])),
)


def access(text, cues):
    for a,b,k in matches(text, SECRETS):
        v = text[a:b]
        if k in {"ЛОГИН", "ПАРОЛЬ", "ТОКЕН"} and not any(c.isdigit() for c in v):
            continue
        if k == "ПАРОЛЬ" and not any(c.isalpha() for c in v):
            continue
        if k == "ЛОГИН" and len(v) > 64:
            continue
        yield a,b,k
    for m in rules.IPV6.finditer(text):
        value = m[0].rstrip(".")
        if value.count(":") >= 2 and not rules.MAC.fullmatch(value) and rules.ip_valid(value):
            yield m.start(), m.start()+len(value), "IP"


LOCATION = (
    ("ИНДЕКС", pattern(r"(?:почтовый )?индекс(?: отправителя| получателя)?|(?:zip|postal) code|postcode", r"\d{5,6}")),
    ("СТРАНА", pattern(r"страна(?: проживания| регистрации)?|гражданство|country|citizenship", r"[A-Z]{2}")),
    ("УЛИЦА", pattern(r"улица|street", rf"(?i:{rules.STREET_TYPE}) +{rules.STREET_NAME}", fields.END)),
)
AREA = re.compile(rf"\b(?:стран[ау] и регион|country and region){GAP}({fields.PLACE})[,;] +({fields.PLACE}){fields.END}", re.I)


def address(text, cues):
    for a,b,k in matches(text, LOCATION):
        if k == "СТРАНА" and text[a:b] not in pii_checks.ISO_COUNTRIES:
            continue
        if k == "ИНДЕКС" and re.search(r"(?:массы|выпуска|цен|версии|документа)\b", text[max(0,a-18):a], re.I):
            continue
        yield a,b,k
    for m in AREA.finditer(text):
        if eligible(text, m) and m[1] in rules.COUNTRIES:
            yield *m.span(1), "СТРАНА"
            yield *m.span(2), "МЕСТОПОЛОЖЕНИЕ"


JOB = (
    ("ОТРАСЛЬ", pattern(r"отрасль|вид отрасли|сфера деятельности|(?:industry(?: sector)?|sector)"
                        r"(?: (?:recorded as|is|was))?|"
                        r"отрасль, (?:указанная|названная) в \w+", fields.PHRASE, fields.END)),
    ("ДОЛЖНОСТЬ", pattern(r"должность в (?:штатном расписании|организации|компании)|job title(?: is| was)?|"
                          r"кем (?:работает|оформлен[а]?)(?: сотрудник| сотрудница| работник)?|"
                          r"(?:оформить|принять|оформили|приняли) (?:сотрудника|работника) как",
                          fields.PHRASE, fields.END)),
)
SALARY = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:[ ,\u00a0]\d{3}){1,3}|\d{4,9})"
                    r" *(?:₽|руб\.?|рублей|рубля|евро|долларов|USD|RUB|EUR|[$€])"
                    r" +(?:ежемесячно|ежегодно|еженедельно|за (?:месяц|год)|per (?:month|year)|monthly|annually)"+END, re.I)
PAY = re.compile(r"\b(?:зарплат\w*|заработн\w* плат\w*|оклад\w*|заработок|salary|pay|wage)\b", re.I)
STOP = re.compile(r"\b(?:и|или|по|не|нет|да|пока|его|her|his|of|в|до|вам|важна|компании|организации|"
                  r"is|was|before|after|field|under|sector|and|not|for|from|recorded|"
                  r"экономики|сотрудника|эта|этажа|работает|неизвестн\w*|является|указан\w*|пропущен\w*)\b", re.I)


def job(text, cues):
    for a,b,k in matches(text, JOB):
        v = text[a:b]
        if (STOP.match(v) or answers.SKIP_JOB.search(v) or re.match(r"[«\"']", v)
                or re.search(r"(?:укажите|назовите|введите|ваша|вашу)\s+\S+[\s:|]*$", text[max(0,a-40):a], re.I)):
            continue
        yield a,b,k
    for m in SALARY.finditer(text):
        if PAY.search(text[max(0,m.start()-96):m.start()]):
            yield *m.span(), "ЗАРПЛАТА"
    for m in rules.ORG.finditer(text):
        if (m[0].startswith(("АО ", "ООО ", "ПАО ", "ЗАО ", "ОАО ")) and
                not rules.BANK_WORD.search(m[0]) and
                re.search(r"\b(?:контрагент\w*|юрлиц\w*|организаци\w*|компани\w*)\b",
                          text[max(0,m.start()-64):m.start()], re.I)):
            yield *m.span(), "ОРГАНИЗАЦИЯ"


GROUPS = {"documents": documents, "birth": birth, "finance": finance, "access": access,
          "address": address, "job": job}
OVERRIDE = {**answers.OVERRIDE, "ОТРАСЛЬ": prose.PERSON | {"УЛИЦА"},
            "ОРГАНИЗАЦИЯ": prose.PERSON, "ДОЛЖНОСТЬ": prose.PERSON | {"ОТРАСЛЬ"},
            "ВУ_НОМЕР": {"ИНДЕКС"}, "ПАСПОРТ_НОМЕР": {"ИНДЕКС"},
            "КАРТА_CVV": {"КАРТА_PIN"}, "ПАРОЛЬ": {"ЛОГИН"}}
KEYWORD = re.compile(r"(?:correspondent_account|settlement_account|personal_account|bank_name|"
                      r"salary|industry|country|organization|occupation|корреспондентский|расч[её]тный)", re.I)


def candidates(text):
    cues = text.replace("_", " ")
    for group, fn in GROUPS.items():
        for span in fn(text, cues):
            yield group, span


def apply(text, predictions, proposals, skip=None, replace=True):
    result = set(predictions)
    if skip != "labels":
        for a,b,k in predictions:
            if k in prose.PERSON | {"ЛОГИН"} and KEYWORD.fullmatch(text[a:b]):
                if re.match(r"(?:[\t :=|]+(?:\d|сч[её]т)|[ \t]*[=:|])", text[b:b+22], re.I):
                    result.discard((a,b,k))
            if k == "ДАТА_РОЖДЕНИЯ" and re.search(
                    r"\bдата (?:подачи|регистрации|отправки|получения)(?: \w+)?[\s:=-]+$",
                    text[max(0,a-48):a], re.I):
                result.discard((a,b,k))
    for group, (a,b,k) in proposals:
        if group == skip:
            continue
        overlaps = {(i,j,t) for i,j,t in result if i < b and j > a}
        if overlaps and not replace:
            continue
        def compatible(span):
            i,j,t = span
            if t == k == "УЛИЦА" and i < a and j <= b and text[i:a].strip().lower() in {"улица","street"}:
                return True
            return a <= i < j <= b and (t == k or t in OVERRIDE.get(k, ()))
        if all(map(compatible, overlaps)):
            result.difference_update(overlaps)
            result.add((a,b,k))
    return result
