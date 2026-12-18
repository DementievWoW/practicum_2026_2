"""Context-bound candidate groups for address, identity, accounts and employment."""
import re
from datetime import date

import cpu90_context as context
import cpu90_fields as fields
import cpu90_prose as prose
import pii_rules as rules
import v3_lexicon as lex


# Captions must be bounded and may contain a single answer marker in the following turn.
SEP = r"""[\s»"']{0,4}(?:[:=→⇒|/;—–-]|\?[ \t]*\r?\n[ \t]*[—–-]|\.[ \t]*\r?\n[ \t]*[—–-])[\s«"']{0,5}"""
END = r"""(?=$|[\s»"',;|!?)}\]]|\.(?!\w))"""
ADDRESS_CUE = re.compile(r"\b(?:адрес\w*|доставк\w*|индекс|почтов\w*|прожива\w*|"
                         r"регистрац\w*|дом|ул\.|улиц\w*|д\. *\d|street|address|postal|postcode)\b", re.I)
POST = re.compile(r"(?<![\d.-])\d{6}(?=,|[ \t]*\r?\n)")
HOUSE = re.compile(r"\b(?:д\.|дом|кв\.) *\d+", re.I)
TOWN = re.compile(rf"\b(?i:{lex._CITY})[ \t]*{lex._CAP}(?: +{lex._CAP})?(?=,|[ \t]*\n|$)")
STREET = re.compile(rf"\b(?i:алле[яеию]|набережн(?:ая|ой)|наб\.|проспект[ае]?|улиц[аеуы]|ул\.|"
                    rf"шоссе|пер\.|переул(?:ке|ок|ка)|бульвар[еа]?)[ \t]+{lex._CAP}(?: +{lex._CAP}){{0,2}}"
                    r"(?=[,;\n]|$)")
COUNTRY = re.compile(r"(?<![\w-])[А-ЯЁ][а-яё-]+(?=,)")
ENGLISH = r"[A-Z][a-z]+(?:[-'][A-Za-z]+)?(?: +[A-Z][A-Za-z'-]+){0,3}"
POSTCODE = r"(?:[a-z]{1,2}\d[a-z\d]?\s?\d[a-z]{2}|\d{5,6}(?:-\d{4})?|[a-z]\d[a-z]\s?\d[a-z]\d)"
NAMES = prose.PERSON


def field(cue, value):
    return re.compile(rf"(?<![\w-])(?:{cue})(?:{SEP})(?P<value>{value}){END}", re.I)


def extract(text, patterns):
    for k, pattern in patterns:
        for m in pattern.finditer(text):
            v = m["value"]
            if fields.NEGATIVE.search(text[max(0, m.start()-36):m.start()]):
                continue
            if fields.BLANK.fullmatch(v) or not context.allowed(text, *m.span("value"), k):
                continue
            yield *m.span("value"), k


ADDRESSES = (
    ("ИНДЕКС", field(r"postal code|post ?code|zip(?: code)?|почтовый индекс|индекс", POSTCODE)),
    ("ДОМ_КВАРТИРА", field(r"(?:house|building) and (?:apartment|unit|flat)",
                           r"\d+[a-z]?,? +(?:flat|apartment|apt\.?|unit) +\d+[a-z]?")),
    ("МЕСТОПОЛОЖЕНИЕ", field(r"county|province|state|district|region", ENGLISH)),
    ("УЛИЦА", field(r"street(?: name)?", ENGLISH)),
)


def address(text):
    yield from extract(text, ADDRESSES)
    if not ADDRESS_CUE.search(text):
        return
    for pattern, kind in ((POST, "ИНДЕКС"), (rules.REGION, "МЕСТОПОЛОЖЕНИЕ"),
                          (TOWN, "ГОРОД"), (STREET, "УЛИЦА"), (COUNTRY, "СТРАНА")):
        for match in pattern.finditer(text):
            if kind == "СТРАНА" and match[0] not in rules.COUNTRIES:
                continue
            area = text[max(0, match.start()-150):match.end()+150]
            if ((HOUSE.search(area) or STREET.search(area)) and
                    (TOWN.search(area) or POST.search(area) or rules.REGION.search(area))):
                yield *match.span(), kind


LOGIN = r"[a-z][\w+-]*(?:\.[\w+-]+)*"
CREDENTIALS = (
    ("ЛОГИН", field(r"user(?:[_ -]?(?:name|id))?|account[_ -]?name|login|principal|логин|имя для входа", LOGIN)),
    ("ЛОГИН", re.compile(rf"\b(?:логин|имя для входа|login|username|identifiant)\s+"
                         rf"(?:по-прежнему|остал(?:ся|ось)|теперь|is|was|é|est)\s+(?P<value>{LOGIN}){END}", re.I)),
    ("ПАРОЛЬ", re.compile(r"\b(?:пароль|password|senha|mot de passe)\b"
                          r"(?:[ \t]+[\w-]+){0,5}?\s+(?:на|é|is|est|to)\s+"
                          r"""(?P<value>[^\s"'«»,;]{6,96}?)(?=[\s,;]|\.(?:\s|$)|$)""", re.I)),
    ("ТОКЕН", field(r"api[_ -]?key|access[_ -]?token|auth[_ -]?token|ключ доступа|жетон|"
                    r"jeton d['’]accès|токен|token", fields.SHAPES["ТОКЕН"])),
    ("COOKIE", field(r"(?:set-)?cookie(?: reçu)?", fields.SHAPES["COOKIE"])),
)
KEY = re.compile(r"\b(?:api|авторизаци\w*|аутентификаци\w*)\b[^\r\n,;]{0,40}?"
                 r"(?:ключ|токен)\s+([\w-]{15,180})" + END, re.I)


def account(text):
    for a,b,k in extract(text, CREDENTIALS):
        v = text[a:b]
        if k in {"ЛОГИН", "ПАРОЛЬ", "ТОКЕН"} and v.isalpha():
            continue
        if k == "ПАРОЛЬ" and not any(c.isdigit() for c in v):
            continue
        yield a,b,k
    for m in KEY.finditer(text):
        if not m[1].isalpha():
            yield *m.span(1), "ТОКЕН"


DOCUMENTS = (
    ("ВУ_СЕРИЯ", field(r"серия (?:ву|водительского удостоверения|прав)", fields.SHAPES["ВУ_СЕРИЯ"])),
    ("ПТС", field(r"эптс|птс|паспорт тс", fields.SHAPES["ПТС"])),
    ("ОСАГО", field(r"(?:полис )?осаго|osago", fields.SHAPES["ОСАГО"])),
    ("ВУ_НОМЕР", re.compile(r"\bсери[яию] (?:ву|водительского удостоверения|прав)[ :]+"
                            r"\d{2} *[а-яa-z0-9]{2}[,;\s]+(?:и )?(?:номер|№)[ :]+(?P<value>\d{6})"+END, re.I)),
    ("ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", re.compile(r"\bкод подразделения(?: там| паспорта)?[\s:=-]+"
                                            r"(?P<value>\d{3}[- ]\d{3})"+END, re.I)),
    ("ОТЧЕСТВО", field(r"patronymic(?: as (?:printed|written))?", r"[a-z-]{3,48}")),
)
BORN = re.compile(rf"\b(?i:born (?:on |in )?|date of birth[ :=]+)(?P<dob>\d{{4}}-\d\d-\d\d)"
                  rf"(?: (?i:in|at) (?P<place>{ENGLISH}))?{END}")
DOB = re.compile(rf"\b(?i:дата (?:его |е[её] |моего |вашего )?рождения)[\s—:=-]+"
                 rf"(?P<dob>{lex._BIRTH_DATE}){END}")
ISSUER = re.compile(r"\b(?:орган,? выдавший паспорт|кем выдан паспорт|орган выдачи)"
                    r"[^\n]{0,36}?\?\s*[—–-]\s*", re.I)


def identity(text):
    yield from extract(text, DOCUMENTS)
    for m in BORN.finditer(text):
        try:
            date.fromisoformat(m["dob"])
        except ValueError:
            continue
        yield *m.span("dob"), "ДАТА_РОЖДЕНИЯ"
        if m["place"]:
            yield *m.span("place"), "МЕСТО_РОЖДЕНИЯ"
    for m in DOB.finditer(text):
        try:
            date(int(m["year"]), lex._MONTHS.index(m["month"].lower()) + 1, int(m["day"]))
        except ValueError:
            continue
        yield *m.span("dob"), "ДАТА_РОЖДЕНИЯ"
    for m in ISSUER.finditer(text):
        value = context.ISSUER.match(text, m.end())
        if value and prose.AUTHORITY.search(value[0]):
            yield *value.span(), "ПАСПОРТ_КЕМ_ВЫДАН"


FINANCE = (
    ("ЭСП", field(r"(?:номер )?(?:эсп|электронного средства платежа|электронного кошелька)"
                  r"(?: в \w{3,15})?", fields.SHAPES["ЭСП"])),
    ("SWIFT", field(r"(?:bic/)?swift(?:[- ]code)?", fields.SHAPES["SWIFT"])),
    ("КАРТА_PIN", re.compile(r"\b(?:pin|пин(?:-код)?)(?: (?:этой|вашей|банковской))? карты"
                             r"[\s:—=-]{1,8}(?P<value>\d{4})"+END, re.I)),
    ("КАРТА_СРОК", field(r"expiry|expiration|valid thru", fields.SHAPES["КАРТА_СРОК"])),
)
PAY = re.compile(r"\b(?:зарплат[ауые]|оклад|salary|pay)\b[^\n;]{0,25}?\s*"
                 r"(?P<value>(?:(?:gbp|usd|eur|rub|cad|[$€£]) *\d{1,3}(?:[ ,]\d{3})+"
                 r"(?: per (?:month|year)|/(?:yr|mo))?|\d{1,3}(?:[ \u00a0]\d{3})+ (?:евро|долларов|рублей)"
                 r" (?:в|за) (?:месяц|год)))"+END, re.I)
JOB = re.compile(r"\b(?:job title|position|должность(?: (?:сотрудника|заказчика|работника|клиента))?)"
                 r"(?: is |[ \t]*[—:→=][ \t]*)(?P<value>[^\W\d_][\w-]*(?: [^\W\d_][\w-]*){0,5})"
                 r"(?=$|[.,;\n|])", re.I)


def work(text):
    for a,b,k in extract(text, (*FINANCE, ("ЗАРПЛАТА", PAY), ("ДОЛЖНОСТЬ", JOB))):
        if k == "КАРТА_СРОК" and not context.CARD.search(text[max(0,a-96):a]):
            continue
        if k == "ДОЛЖНОСТЬ" and re.search(r"\b(?:не|нет|vacant|unknown|открыта|свободна)\b", text[a:b], re.I):
            continue
        yield a,b,k
    for m in rules.ORG.finditer(text):
        if rules.BANK_WORD.search(m[0]):
            yield *m.span(), "БАНК"


GROUPS = {"address": address, "account": account, "identity": identity, "work": work}
OVERRIDES = {
    **{k: NAMES for k in ("БАНК", "УЛИЦА", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ", "ПАРОЛЬ", "ОТЧЕСТВО",
                          "ПАСПОРТ_КЕМ_ВЫДАН", "МЕСТО_РОЖДЕНИЯ")},
    "ЭСП": {"ИНН_ЮЛ", "ТЕЛЕФОН"}, "ИНН_ФЛ": {"ОСАГО"}, "ИНН_ЮЛ": {"ОСАГО"},
    "ВУ_НОМЕР": {"ИНДЕКС"},
}


def candidates(text):
    for group, fn in GROUPS.items():
        for span in fn(text):
            yield group, span
    for a,b,k in context.proposals(text):
        if k in {"МЕСТО_РОЖДЕНИЯ", "УЛИЦА", "ГОРОД"}:
            yield "address", (a,b,k)
        if k in {"ИНН_ФЛ", "ИНН_ЮЛ"}:
            yield "identity", (a,b,k)


def apply(text, predictions, proposals, skip=None, replace=True):
    result = set(predictions)
    if skip != "account":
        for a,b,k in predictions:
            if k == "COOKIE" and text[a] in "\"'«" and b > a+1 and "=" in text[a:b]:
                result.remove((a,b,k))
                result.add((a+1,b,k))
            if k == "ТОКЕН" and text[b-1] == "." and b > a+1 and (b == len(text) or text[b].isspace()):
                result.remove((a,b,k))
                result.add((a,b-1,k))
    for group, (a,b,k) in proposals:
        if group == skip:
            continue
        conflicts = {(x,y,t) for x,y,t in result if x < b and y > a}
        if conflicts and not replace:
            continue
        if all(a <= x < y <= b and (t == k or t in OVERRIDES.get(k, ())) for x,y,t in conflicts):
            result.difference_update(conflicts)
            result.add((a,b,k))
    return result
