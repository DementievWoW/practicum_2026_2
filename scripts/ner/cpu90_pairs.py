"""Resolve document fields in prose and align typed columns to original text offsets."""
import re

import cpu90_answers as answers
import cpu90_context as context
import cpu90_evidence as evidence
import cpu90_fields as fields
import cpu90_scope as scope
import cpu90_typography as ty
import pii_checks


# Select a single document type. An intervening document can change the
# interpretation of the same four or six digits, including on one line.
DOC = re.compile(
    r"\b(?:(?:техническ\w* |тех)?паспорт\w* (?:тс|транспортного|изделия|оборудования|продукции|"
    r"устройства|станка|прибора|объекта|товара|здания|машины|агрегата|качества|безопасности)"
    r"|(?:technical|product|device|machine|vehicle) passport|техническ\w* паспорт\w*"
    r"|(?P<passport>паспорт(?:а|е|ом|ные|ных)?|passport)"
    r"|(?P<driver>в/?у|водительск\w+ (?:удостоверени\w+|прав\w*)|(?:driving|driver'?s?) licen[cs]e)"
    r"|э?птс|свидетельств\w*|полис\w*|договора?|заказ\w*|заявк\w*|телефон\w*|"
    r"order|contract|ticket|phone|invoice|receipt)\b", re.I)
KIND = {"passport": "ПАСПОРТ", "driver": "ВУ"}
SERIES = r"\d{2}[ -]?(?:\d{2}|[А-ЯЁA-Z]{2})"
NUMBER = r"\d{3} ?\d{3}"
DIVISION = r"\d{3}[- ]?\d{3}"
ROLES = (
    ("СЕРИЯ", ty.signed(r"сери[ияю]|series", SERIES)),
    ("НОМЕР", ty.signed(r"номер(?:ом)?|number|no\.?|№", NUMBER)),
    ("КОД_ПОДРАЗДЕЛЕНИЯ", ty.signed(
        r"код(?: подразделения| органа выдачи)?|(?:subdivision|department|division|office) code", DIVISION)),
)
ISSUER = re.compile(
    rf"\b(?i:кем выдан|выдан(?:о)?|орган выдачи|issued by|issuing authority|issuer|выдачи)"
    rf"(?i: (?:стоит|указано|записано|is))?{ty.GAP}"
    r"(?P<value>[А-ЯЁA-Z][А-ЯЁA-Zа-яёa-z-]+(?: +(?:[А-ЯЁA-Zа-яёa-z-]+|г\.|р-н|№|\d+)){1,13})"
    r"""(?=$|[\r\n,;"»\])]|[.](?!\w)| +\()""")
AGENCY = re.compile(r"\b(?:(?:гу|у|о)?(?:мвд|фмс)|овд|паспортн\w* (?:бюро|стол\w*)|"
                    r"passport office|ministry|department of)\b", re.I)


def document_kind(t, stop):
    left = t[max(0, stop-125):stop]
    result = None
    for m in DOC.finditer(left):
        result = KIND.get(m.lastgroup) if ty.eligible(left, m) else None
    return result


def identities(t):
    if not DOC.search(t):
        return
    for role, pattern in ROLES:
        for m in pattern.finditer(t):
            kind = document_kind(t, m.start())
            if not kind or not ty.eligible(t, m):
                continue
            value = m["value"]
            if role == "КОД_ПОДРАЗДЕЛЕНИЯ":
                if kind != "ПАСПОРТ" or ("-" not in value and "подразделен" not in m[0].lower()
                                          and "code" not in m[0].lower()):
                    continue
            if role == "СЕРИЯ" and kind == "ПАСПОРТ" and not value[-2:].isdigit():
                continue
            yield *m.span("value"), kind + "_" + role
    for m in ISSUER.finditer(t):
        if (AGENCY.search(m["value"]) and document_kind(t, m.start()) == "ПАСПОРТ"
                and ty.eligible(t, m)):
            yield *m.span("value"), "ПАСПОРТ_КЕМ_ВЫДАН"


# Parse simple delimited tables without changing separator or quote offsets.
# Only trust a row if it aligns with the header and at least two distinct
# declared fields have valid values. Skip rows with unbalanced cell quotes.
SCHEMA = {
    "ЛОГИН": (r"username|user name|login|логин|имя пользователя", scope.LOGIN),
    "ПАРОЛЬ": (r"пароль|password|passphrase|passwd|pwd", r"""[^\s"«»]{5,128}"""),
    "КАРТА_PAN": (r"номер карты|card (?:number|no)|pan", scope.PAN),
    "КАРТА_СРОК": (r"срок(?: действия)?|exp(?:iry|iration)?(?: date)?|valid thru", ty.EXPIRY),
    "КАРТА_CVV": (r"cvv2?|cvc2?|security code", r"\d{3,4}"),
    "КАРТА_PIN": (r"(?:card )?pin|пин(?: код)?(?: карты)?", r"\d{4}"),
    "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": (r"код подразделения|(?:sub)?division code", DIVISION),
    "СЕРИЯ": (r"серия|series", SERIES),
    "НОМЕР": (r"номер|number|no\.?|№", NUMBER),
    "ИНН_ФЛ": (r"инн(?: (?:сотрудника|фл|работника|физлица))?", r"\d{12}"),
    "ИНН_ЮЛ": (r"инн (?:юл|организации|компании|юрлица)", r"\d{10}"),
    "ОГРН": (r"огрн|ogrn", r"\d{13}"),
    "СНИЛС": (r"снилс|snils", context.SHAPES["СНИЛС"]),
    "ЗАРПЛАТА": (r"заработная плата|зарплата|оклад|salary|pay", ty.AMOUNT.pattern),
    "БИК": (r"бик|bik", r"\d{9}"),
    "SWIFT": (r"swift(?: bic)?", r"[a-z]{6}[a-z0-9]{2}(?:[a-z0-9]{3})?"),
    "EMAIL": (r"e ?mail|электронная почта", r"[\w.+-]+@[\w.-]+\.[a-z]{2,20}"),
}
COLUMNS = {k: (re.compile(name, re.I), re.compile(shape, re.I)) for k, (name, shape) in SCHEMA.items()}
SPLIT = [re.compile(s) for s in (r"\|", r";", r"\t", ",", r" {2,}")]
LINE = re.compile(r"[^\r\n]+")
QUOTES = {'"': '"', "'": "'", "«": "»"}


def cells(line, split):
    start = 0
    for end in [*(m.start() for m in split.finditer(line)), len(line)]:
        a, b = start, end
        start = end + 1
        while a < b and line[a].isspace():
            a += 1
        while b > a and line[b-1].isspace():
            b -= 1
        if a + 1 < b and QUOTES.get(line[a]) == line[b-1]:
            a, b = a+1, b-1
        yield a, b


def column(name):
    key = re.split(r" *[/⁄:] *", name.replace("_", " "))[-1]
    return next((k for k, (caption, _) in COLUMNS.items() if caption.fullmatch(key)), None)


def tables(t):
    schema = None
    for line in LINE.finditer(t):
        s = line[0]
        if len(s) > 2048:
            schema = None
            continue
        if schema:
            spans = list(cells(s, delim))
            matches = []
            if len(spans) == len(schema) and all('"' not in s[a:b] for a, b in spans):
                for (a, b), k in zip(spans, schema):
                    v = s[a:b]
                    if (not k or not COLUMNS[k][1].fullmatch(v) or fields.BLANK.fullmatch(v)
                            or answers.MISSING.fullmatch(v) or not context.allowed(s, a, b, k)):
                        continue
                    if k in {"СЕРИЯ", "НОМЕР"}:
                        if not doc or (doc == "ПАСПОРТ" and not v[-2:].isdigit()):
                            continue
                        k = doc + "_" + k
                    if k == "КАРТА_PIN" and "КАРТА_PAN" not in schema:
                        continue
                    matches.append((line.start()+a, line.start()+b, k))
                if len({k for _, _, k in matches}) >= 2:
                    yield from matches
                    continue
            schema = None
        if not any(c.isalpha() for c in s):
            continue
        for delim in SPLIT:
            if not delim.search(s):
                continue
            headings = list(cells(s, delim))
            if len(headings) > 48:
                continue
            keys = [column(s[a:b]) for a, b in headings]
            if len(set(keys) - {None}) >= 2:
                schema = keys
                doc = document_kind(t, line.end())
                break

LOGINS = (
    ty.signed(r"логин(?:ом|а|у)?|уч[её]тн\w* (?:имя|именем)|имя уч[её]тной записи|"
              r"(?:sign|log) in (?:with|using|as)|user[ _-]?name|login(?: name)?", scope.LOGIN),
    ty.signed(r"(?:для входа|(?:в )?(?:окне|форме|поле) (?:входа|логина|авторизации))"
              r"(?: (?:введите|укажите|используйте))?", scope.LOGIN),
    re.compile(rf"""(?<![\w.@-])(?P<value>{scope.LOGIN})[»"']? +(?i:(?:as (?:your |the )?(?:user ?name|login)"""
               r"|в качестве логина|как логин))\b"),
)
ACCESS = (
    ("ТОКЕН", ty.signed(r"(?:ключ (?:доступа|api)|api[ _-]?key|(?:access|auth|api) token)", fields.SHAPES["ТОКЕН"])),
    ("COOKIE", ty.signed(r"(?:set-)?cookie(?: value| header)?", fields.SHAPES["COOKIE"])),
)


def access(t):
    for p in LOGINS:
        for m in p.finditer(t):
            a, b = m.span("value")
            if (ty.eligible(t, m) and t[b:b+1] != "@" and re.search(r"[\d_.-]", t[a:b])
                    and not re.search(r"\.(?:com|ru|org|net|invalid|test)$", t[a:b], re.I)):
                yield a, b, "ЛОГИН"
    for a, b, k in ty.match(t, ACCESS):
        if k == "COOKIE" or (re.search("[a-z]", t[a:b], re.I) and re.search(r"[\d_.-]", t[a:b])):
            yield a, b, k


PAYMENT = (
    ("КАРТА_PAN", ty.signed(r"карт[аыеу] (?:с )?(?:номером|номер|№)|"
                            r"(?:card|embossed) (?:number|no\.?)(?: reads)?|card_number", scope.PAN)),
    ("КАРТА_СРОК", ty.signed(r"ending date|expir(?:es on|y date)|срок истекает", ty.EXPIRY)),
    ("КАРТА_CVV", ty.signed(r"(?:cvv2?|cvc2?)(?: (?:стоит|указан|записан|равен|is))?", r"\d{3,4}")),
    ("ЭСП", ty.signed(r"\(эсп\)|electronic payment (?:instrument )?number", fields.SHAPES["ЭСП"])),
    ("БИК", ty.signed(r"(?:бик|bik) */ *swift(?: bic)?", r"\d{9}")),
)
BANK = re.compile(r"""\b(?:ПАО|АО|ООО|ОАО|ЗАО|АКБ)(?: +(?:КБ|АКБ|Банк))? +[«"][^«»"\r\n]{2,78}[»"]""")
BANK_CUE = re.compile(r"\b(?:банк[аеу]?|кредитн\w+ организаци\w*|бик|swift|корсч[её]т|bank|bik)\b", re.I)
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){10,30}\b")


def finance(t):
    for m in IBAN.finditer(t):
        if (pii_checks.iban_valid(m[0]) and ty.eligible(t, m)
                and re.search(r"\b(?:iban|ибан|account|сч[её]т)\b", t[max(0, m.start()-62):m.start()], re.I)):
            yield *m.span(), "IBAN"
    for a, b, k in ty.match(t, PAYMENT):
        prefix = t[max(0, a-80):a]
        if k == "КАРТА_СРОК" and not ty.CARD_CUES.search(prefix):
            continue
        if k == "КАРТА_PAN":
            if evidence.SERVICE.search(prefix) or not ty.CARD_CUES.search(prefix.replace("_", " ")):
                continue
            if re.match(r"[ -]\d", t[b:]):
                continue
        yield a, b, k
    for m in BANK.finditer(t):
        if (re.search("банк|bank", m[0], re.I)
                and BANK_CUE.search(t[max(0, m.start()-60):m.start()] + " " + t[m.end():m.end()+45])
                and ty.eligible(t, m) and context.allowed(t, *m.span(), "БАНК")):
            yield *m.span(), "БАНК"


MORE = (
    ("ОСАГО", ty.signed(r"osago (?:cover|policy|insurance)|полис (?:страхования )?осаго", fields.SHAPES["ОСАГО"])),
    ("ПТС", ty.signed(r"э?птс(?: (?:записали|переписали|указаны|взяли))? (?:номер|реквизиты|данные)"
                      r"|(?:series and number of the )?vehicle title", fields.SHAPES["ПТС"])),
    ("ИНДЕКС", ty.signed(r"(?:почтовый )?индекс (?:на (?:конверте|посылке)|для отправки)|"
                         r"(?:куда|адрес доставки)(?=.{0,21}?(?:г\.|город|ул\.))", r"\d{6}")),
)
PHONE = re.compile(r"(?<![\w+])\+[1-9]\d{0,2}[- ](?:\(\d{2,4}\)|\d{2,4})[- ]\d{2,4}[- ]\d{2,4}"
                   rf"(?:[- ]\d{{2,4}})?{ty.END}")
HOUSE = re.compile(r"\b(?:д\.|дом) +\d{1,4}[а-я]?(?:/\d{1,4})?(?:,? +(?:корп\.|корпус|стр\.) +\d{1,3})?"
                   rf",? +(?:кв\.|квартира|офис|помещение) +\d{{1,4}}[а-я]?{ty.END}", re.I)
LATIN_NAME = re.compile(
    r"\b([A-Z][a-z]{2,24}) +([A-Z][a-z]{1,23}(?:ovich|evich|ich|ovna|evna|ichna)) +"
    r"([A-Z][a-z]{1,24}(?:ov|ev|in|sky|skiy|ova|eva|ina|skaya))\b")


def contacts(t):
    yield from ty.match(t, MORE)
    for m in PHONE.finditer(t):
        if (10 <= sum(c.isdigit() for c in m[0]) <= 15 and ty.eligible(t, m)
                and not evidence.REFERENCE.search(t[max(0, m.start()-60):m.start()])):
            yield *m.span(), "ТЕЛЕФОН"
    for m in HOUSE.finditer(t):
        if ty.eligible(t, m):
            yield *m.span(), "ДОМ_КВАРТИРА"
    for m in LATIN_NAME.finditer(t):
        if ty.eligible(t, m):
            for i, k in enumerate(("ИМЯ", "ОТЧЕСТВО", "ФАМИЛИЯ"), 1):
                yield *m.span(i), k


# Guard against non-personal serials and version strings immediately
# introduced as such, including bracketed values in inventory exports.
SERIAL = re.compile(
    r"\b(?:серийный номер(?: [а-яё-]{3,25})?|номер (?:протокола|поручения)|"
    r"плат[её]жно\w* поручени\w*|инструкци[яию]|штрих[ -]?код[уа]?|заводской номер|"
    r"(?:номер|идентификатор) (?:записи|строки)(?: журнала)?|catalog(?:ue)? (?:number|id)|"
    r"delivery note|(?:hardware|board|equipment|product) serial(?: number)?)"
    r"""(?: is)?[ \t:=#№"«\[\]-]{1,9}$""", re.I)
VERSION = re.compile(r"""\b(?:firmware[_ -]build|build[_ -]number|ревизия|revision)[ \t:=#№"«\[-]{1,8}$""", re.I)


def unrelated(t, a, b, k):
    left = t[max(0, a-75):a]
    if k == "ПАСПОРТ_КЕМ_ВЫДАН":
        return not any(c.isalpha() for c in t[a:b])
    if k in evidence.RECORDS:
        return bool(SERIAL.search(left))
    if k == "IP":
        return bool(VERSION.search(left))
    return False


GROUPS = {"tables": tables, "identities": identities, "access": access, "finance": finance, "contacts": contacts}
NUMERIC = {"ИНДЕКС", "ТЕЛЕФОН", "ИНН_ФЛ", "ИНН_ЮЛ", "ДОМ_КВАРТИРА"}
OVERRIDE = {
    "ПАСПОРТ_НОМЕР": {"ИНДЕКС", "ДОМ_КВАРТИРА"},
    "ВУ_НОМЕР": {"ИНДЕКС", "ДОМ_КВАРТИРА"},
    "ПАСПОРТ_КЕМ_ВЫДАН": {"ОРГАНИЗАЦИЯ", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ"},
    "КАРТА_PAN": NUMERIC | {"КАРТА_PIN", "КАРТА_CVV", "СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ"},
    "БАНК": {"ОРГАНИЗАЦИЯ"}, "ОСАГО": NUMERIC, "ПТС": NUMERIC | {"КАРТА_PAN", "ОГРН"},
    "ТОКЕН": NUMERIC | {"ФАМИЛИЯ", "ЛОГИН"}, "COOKIE": NUMERIC | {"ЛОГИН", "ТОКЕН"},
    "ТЕЛЕФОН": {"ИНДЕКС", "ИНН_ЮЛ"}, "ЭСП": NUMERIC,
    "ФАМИЛИЯ": {"УЛИЦА"},
}


def candidates(text):
    t = text.translate(ty.TRANSLATION)
    for group, fn in GROUPS.items():
        for span in fn(t):
            yield group, span


def apply(text, predictions, proposals, skip=None, replace=True):
    result = set(predictions)
    for group, (a, b, k) in proposals:
        if group == skip:
            continue
        overlaps = {(i, j, label) for i, j, label in result if i < b and j > a}
        if overlaps and not replace:
            continue
        if all(a <= i < j <= b and (label == k or label in OVERRIDE.get(k, ()))
               for i, j, label in overlaps):
            result.difference_update(overlaps)
            result.add((a, b, k))
    if replace and skip != "labels" and result:
        t = text.translate(ty.TRANSLATION)
        result = {s for s in result if not unrelated(t, *s)}
    return result
