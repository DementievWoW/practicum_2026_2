"""Validate structured values with typographic separators and adjacent field captions."""
import re

import cpu90_answers as answers
import cpu90_context as context
import cpu90_fields as fields
import cpu90_prose as prose
import cpu90_records as records
import cpu90_relations as relations


TRANSLATION = str.maketrans({**dict.fromkeys("\u00a0\u2007\u2009\u202f", " "),
                             **dict.fromkeys("‑‐−–", "-"), "‘":"'", "’":"'", "“":'"', "”":'"'})
GAP = r"""[»"']?(?:[\t ]{0,3}(?:[:=→⇒—|(-]|\r?\n)[ \t]{0,5}|[ \t]{1,5})[«"'\[]?"""
END = relations.END
REJECT = re.compile(r"""\b(?:не|нет|без|no|not|never|wrong|example|пример|код ошибки|название поля|"""
                    r"""игнориру\w*|вычеркну\w*|зач[её]ркну\w*)[\s«"']{1,8}$""", re.I)


def signed(caption, shape):
    return re.compile(rf"""(?<![\w-])(?:{caption})[»"']?(?: (?:is|was|use|равен|указан|внесли|записали))?"""
                      rf"{GAP}(?P<value>{shape}){END}", re.I)


def eligible(t, m):
    return not REJECT.search(t[max(0,m.start()-40):m.start()])


def match(t, patterns):
    for k, pattern in patterns:
        for m in pattern.finditer(t):
            if (eligible(t,m) and not answers.MISSING.fullmatch(m["value"])
                    and not fields.BLANK.fullmatch(m["value"])):
                yield *m.span("value"), k


NUM = r"(?:\d{1,3}(?:[ ,]\d{3}){1,3}|\d{3,9})(?:[,.]\d{1,2})?"
CURRENCY = r"(?:руб(?:лей|ля|ль)?\.?|₽|€|USD|RUB|EUR|[$£]|евро|долларов)"
PERIOD = (r"(?:/(?:мес\.?|месяц|год|нед\.?|час|mo|month|year|hr)|(?:за|в) (?:месяц|год|неделю|час)|"
          r"ежемесячно|ежегодно|еженедельно|per (?:month|year|hour|week)|monthly|annually|yearly)")
AMOUNT = re.compile(rf"(?<![\w.,])(?:{CURRENCY} *{NUM}|{NUM} *{CURRENCY}) *{PERIOD}{END}", re.I)
PAY = re.compile(r"\b(?:оклад\w*|заработ\w*|зарплат\w*|з/п|оплат[аеуы] труда|получа[ею]т|"
                 r"сотрудник\w*|зарабатыва\w*|salary|pay(?:roll|check)?|wages?|compensation|earn[s]?)\b", re.I)
NOT_PAY = re.compile(r"\b(?:лимит|аренда|расход\w*|стоимость|тариф\w*|цена|подписк\w*|"
                     r"rent|subscription|cost|budget|price|fee)\b", re.I)


def pay(t):
    for m in AMOUNT.finditer(t):
        clause = re.split(r"[\r\n;!?|]|\.(?=\s)", t[max(0,m.start()-88):m.start()])[-1]
        if PAY.search(clause) and not NOT_PAY.search(clause) and eligible(t,m):
            yield *m.span(), "ЗАРПЛАТА"


MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
EXPIRY = rf"(?:(?:0?[1-9]|1[0-2]) *[/.-] *(?:20)?\d{{2}}|{MONTH} +20\d{{2}})"
CARD_CUES = re.compile(r"\b(?:карт(?:а|ы|е|у|ой|очки)|пластик[аеу]?|card|pan|cvv2?|cvc2?)\b", re.I)
EXP = re.compile(rf"(?<![\w/.-])(?:{EXPIRY})(?![/.+-]\d){END}", re.I)
VALID = re.compile(r"\b(?:год(?:на|ен) до|истекает|срок|до|действ\w*|exp(?:ires?|iry|iration)?|"
                   r"valid(?: thru| until| through)?)\b", re.I)
CARD_DATA = (
    ("КАРТА_PAN", signed(r"номер (?:банковской )?карты|"
                         r"(?:credit |payment |debit )?card (?:number|no\.?|slip)|pan", r"\d(?:[- ]?\d){12,18}")),
    ("КАРТА_CVV", signed(r"(?:cvc2?|cvv2?)(?: code)?|card security code|код безопасности карты", r"\d{3,4}")),
    ("КАРТА_PIN", signed(r"(?:card pin|пин(?:-код)? (?:карты|к карте)|pin (?:карты|for (?:the )?card))",r"\d{4}")),
)


def cards(t):
    if not CARD_CUES.search(t):
        return
    for a,b,k in match(t,CARD_DATA):
        if k == "КАРТА_PAN" and (" " in t[a:b] and any(len(x) == 1 for x in t[a:b].split()[:-1])):
            continue
        if k == "КАРТА_PIN" and re.search(r"\b(?:одноразов\w*|смс|otp|sms)\b", t[max(0,a-32):a], re.I):
            continue
        yield a,b,k
    for m in EXP.finditer(t):
        before = t[max(0,m.start()-90):m.start()]
        if (CARD_CUES.search(before) and VALID.search(before[-40:])
                and not re.search(r"\b(?:гаранти\w*|заявк\w*|срок годности|поставк\w*|order|delivery|invoice)\b",
                                  before[-48:], re.I) and eligible(t,m)):
            yield *m.span(), "КАРТА_СРОК"


DRIVER = r"(?:ву|прав[а]?|водительского удостоверения|(?:driving|driver'?s?) (?:licen[cs]e|permit))"
DOCS = (
    ("ПАСПОРТ_СЕРИЯ", signed(r"сери[яю] (?:внутреннего )?паспорта(?: рф)?|паспортная серия|"
                             r"паспорт(?:а| рф|а рф)? серия|(?:domestic )?passport series",r"\d{2}[ -]?\d{2}")),
    ("ПАСПОРТ_НОМЕР", signed(r"номер (?:внутреннего )?паспорта(?: рф)?|(?:domestic )?passport number", r"\d{3} ?\d{3}")),
    ("ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", signed(r"код подразделения(?: паспорта| в паспорте)?|"
                                           r"passport (?:office|division|department|subdivision) code",r"\d{3}[- ]?\d{3}")),
    ("ВУ_СЕРИЯ", signed(rf"(?:{DRIVER}|licen[cs]e) (?:series|серия)(?: only)?|серия {DRIVER}",r"\d{2}[- ]?[а-яёa-z0-9]{2}")),
    ("ВУ_НОМЕР", signed(rf"{DRIVER} (?:no\.?|number(?: digits)?|номер)|номер {DRIVER}",r"\d{3} ?\d{3}")),
    ("ИНДЕКС", signed(r"почтовый индекс|postal code|zip code",r"\d{3} ?\d{3}")),
)
AUTHORITY = re.compile(r"\b(?:паспорт\w* (?:бюро|стол\w*)|групп\w* уч[её]та|passport office|"
                       r"office of|управлени\w*|отдел\w*|у?фмс|у?мвд|овд|department|ministry)\b", re.I)
AUTH = re.compile(rf"\b(?:орган выдачи паспорта|кем выдан паспорт|паспорт(?: рф)? выдан|"
                  rf"passport (?:issued by|issuing authority|issuer)|issuing authority on the passport)"
                  rf"(?: is| was)?{GAP}", re.I)
CODE = re.compile(r"[,; \t]{1,4}(?:код(?: подразделения)?|code)[: =-]{1,5}(\d{3}[- ]\d{3})"+END,re.I)


def documents(t):
    yield from match(t,DOCS)
    for m in AUTH.finditer(t):
        issuer = context.ISSUER.match(t,m.end())
        if eligible(t,m) and issuer and AUTHORITY.search(issuer[0]):
            yield *issuer.span(),"ПАСПОРТ_КЕМ_ВЫДАН"
            code = CODE.match(t,issuer.end())
            if code:
                yield *code.span(1),"ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ"


SECURITY = (
    ("COOKIE",signed(r"(?:set-)?cookie(?: value| пара)?",fields.SHAPES["COOKIE"])),
    ("ЛОГИН",signed(r"входит как|вош[её]л как|sign-in (?:login|username)|user id|username",r"[\w.-]{3,64}")),
)
PASSWORD = re.compile(r"""\b(?:password|пароль|pwd)(?: (?:box|field|для входа))?(?: is| was)?"""
                      r"""(?:[ \t]*[:=→—|][ \t]*| +)(?:«([^»\n]{4,96})»|"([^"\n]{4,96})"|"""
                      r"""\[([^\]\n]{4,96})\]|([^\s,;|«»"\[\]]{5,96}?))(?=[\s,;|]|\.(?!\S)|$)""", re.I)
REV = re.compile(r"""\[([^\[\]\n]{1,100})\]\s{1,4}(?:under|as|в поле|в графе) +"""
                 r"""(?:(?:the|поле) +)?([a-zа-яё-]+(?: +[a-zа-яё-]+){0,4})""", re.I)
REVERSE = (
    *CARD_DATA,*DOCS,*SECURITY,
    ("ПАРОЛЬ",signed(r"(?:sign-in )?password|пароль",r"[^\s\[\]]{5,96}")),
    ("ТОКЕН",signed(r"(?:access|api) token|токен доступа",fields.SHAPES["ТОКЕН"])),
)


def access(t):
    for a,b,k in match(t,SECURITY):
        if k == "ЛОГИН" and not re.search(r"[._0-9-]",t[a:b]):
            continue
        yield a,b,k
    for m in PASSWORD.finditer(t):
        if not eligible(t,m):
            continue
        i = m.lastindex
        value = m[i]
        if (value.strip() == value and any(c.isalpha() for c in value) and
                re.search(r"[\d!#$%&@_+*=?:-]",value) and not fields.BLANK.fullmatch(value)):
            yield *m.span(i), "ПАРОЛЬ"


def reverse(t):
    for m in REV.finditer(t):
        if not eligible(t,m):
            continue
        for k,pattern in REVERSE:
            if pattern.fullmatch(m[2]+": "+m[1]):
                yield *m.span(1),k
                break


GROUPS = {"pay":pay, "card":cards, "documents":documents, "access":access, "reverse":reverse}
OVERRIDE = {**records.OVERRIDE, "КАРТА_PAN":{"ИНДЕКС","КАРТА_CVV","КАРТА_PIN"},
            "ТОКЕН":{"ИНН_ЮЛ","ИНН_ФЛ","ИНДЕКС"}, "ЛОГИН":prose.PERSON,
            "ПАСПОРТ_КЕМ_ВЫДАН":prose.PERSON | {"ГОРОД","МЕСТОПОЛОЖЕНИЕ","СТРАНА"}}


def candidates(text):
    view = text.translate(TRANSLATION)
    for group,func in GROUPS.items():
        for span in func(view):
            yield group,span


def apply(text, predictions, proposals, skip=None, replace=True):
    result = set(predictions)
    for group,(a,b,k) in proposals:
        if group == skip:
            continue
        conflicts = {(i,j,t) for i,j,t in result if i < b and j > a}
        if conflicts and not replace:
            continue
        def compatible(span):
            i,j,t = span
            if (t == k and i == a-1 and j == b+1
                    and fields.WRAP.get(text[i]) == text[b]):
                return True
            return a <= i < j <= b and (t == k or t in OVERRIDE.get(k,()))
        if all(map(compatible, conflicts)):
            result.difference_update(conflicts)
            result.add((a,b,k))
    return result
