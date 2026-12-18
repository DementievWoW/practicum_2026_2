"""Local evidence for payment, network and coordinate fields in free prose."""
import re

from cpu90_fields import SHAPES
from cpu90_typography import TRANSLATION

# A qualifier must attach to this value. Never search across another number.
NUMBER = re.compile(r"(?<!\w)(?<!\d[./-])\d{3,4}(?!\w|[./-]\d| \d{4}\b)")
CARD = re.compile(r"\b(?:карт(?:очк)?[аыеу]|картой|пластик[аеу]?|card|при оплате|checkout|банкомат\w*|atm|pan)\b", re.I)
BACK = re.compile(r"\b(?:оборот[ае]|обратной сторон[ые]|полос\w* (?:для )?подпис\w*|"
                  r"(?:back|reverse)(?:[ -]of)?(?:[ -](?:the|my|your|a|bank|credit|debit)){0,3}[ -]card|"
                  r"signature (?:strip|panel))\b", re.I)
PIN = re.compile(r"\b(?:пин|pin)(?:[ -]?(?:код|code))?(?: (?:от |для )?(?:банковской )?карты)?"
                 r"(?: (?:is|was|reads|равен|стоит))?[\s=,:|?—«\"-]{1,10}$", re.I)
CVV = re.compile(r"\b(?:cvc|cvv|csc)2?(?: (?:code|код|карты|для не[её]|на карте|из поля|"
                 r"underneath|below|here|is|was|reads|shows|стоит|равен|указан|заполнено|значением)){0,4}"
                 r"""[\s»"'«:=?()|—-]{1,12}$""", re.I)
SECURE = re.compile(r"\b(?:(?:защитн\w*|проверочн\w*) (?:код|цифры)|код (?:защиты|безопасности|проверки)|"
                    r"security (?:code|box|field|digits)|verification (?:value|number))"
                    r"(?: (?:карты|стоит|равен|на обороте|on the back|reads|is|shows|contains)){0,3}"
                    r"""[\s»"'«:=?()|—-]{1,12}$""", re.I)
BACK_CODE = re.compile(r"\b(?:код|цифр[ыау]?|digits?|number|code|стоит|указан[оы]?|reads|is|marked|"
                       r"оборота|обороте|карты|card|подпис\w*|strip|panel)\b[\s|=:?«\"—-]{1,12}$", re.I)
RIGHT = re.compile(r"^[\s,.:—-]{1,8}(?:(?:is |это |the |мой |my |the new ){0,3})"
                   r"(?:cvc2?|cvv2?|(?:card )?security code|(?:защитный код|код безопасности) (?:моей )?карты)\b", re.I)
RIGHT_PIN = re.compile(r"^[\s,.:—-]{1,8}(?:is |это |the |мой |my ){0,3}(?:пин|pin)\b", re.I)
DENY = re.compile(r"\b(?:одноразов\w*|подтверждени\w*|sms|смс|otp|one[ -]time|text message|"
                  r"отказ\w*|ошибк\w*|declin\w*|error|reference|receipt|заказ\w*|чек\w*|парол\w*|"
                  r"sim|сим|телефон\w*|device|unlock|phone)\b", re.I)
CURRENCY = re.compile(r"^\s*(?:[$€₽%]|руб\w*|доллар\w*|сом\w*|dollars?|cents?|eur|usd|gbp)", re.I)
INVALID = re.compile(r"(?:\b(?:не|not|нет|без|no|example|пример)\s+|\d{4}[ -])$", re.I)


def short_codes(t):
    for m in NUMBER.finditer(t):
        a,b = m.span()
        before, after = t[max(0,a-120):a], t[b:b+80]
        left = re.split(r"[;.!]|,\s+(?=\w)", before)[-1][-75:]
        right = re.split(r"[;.!]|\r?\n", after)[0][:60]
        if (CURRENCY.match(after) or INVALID.search(left) or DENY.search(left)
                or re.search(r"\b(?:не|нет|без|no|not|example|пример) (?:cvv2?|cvc2?|пин|pin|код)\b", left, re.I)
                or re.match(r"\s+(?:из (?:смс|sms)|from (?:an? )?(?:sms|text))\b", right, re.I)):
            continue
        card = CARD.search(before) or CARD.search(right)
        back = BACK.search(left)
        if b-a == 4 and card and (PIN.search(left) or RIGHT_PIN.match(right)):
            yield a,b,"КАРТА_PIN"
        elif CVV.search(left) or RIGHT.match(right) or (card and SECURE.search(left)):
            yield a,b,"КАРТА_CVV"
        elif (back and BACK_CODE.search(left) and not re.search(r"\d", left[back.end():]) and
              (card or re.search(r"\bкод (?:с оборота|на обороте)\b", left, re.I))):
            yield a,b,"КАРТА_CVV"
        elif (BACK.search(right) and card and re.match(
                r"^[\s—-]+(?:are|is|from|appears?|on|указан\w*|стоит|на|с)\b[^\d]{0,50}$", right, re.I)):
            yield a,b,"КАРТА_CVV"


ANGLE = r"\d{1,3}\.\d{2,9}"
POINTS = (
    re.compile(rf"(?<![\w.+-])([NS])\s?({ANGLE})°?[\s,;/]{{1,5}}([EW])\s?({ANGLE})°?(?!\w|\.\d)", re.I),
    re.compile(rf"(?<![\w.+-])({ANGLE})°?\s?([NS])[\s,;/]{{1,5}}({ANGLE})°?\s?([EW])(?!\w)", re.I),
)
VERSION = re.compile(r"\b(?:верси[ияю]|сборк[аиу]|релиз[ае]?|firmware|build|release|version)\b", re.I)
MEMORY = re.compile(r"\b(?:hash|checksum|dump|payload|bytes?|timecode|time code|timer|timestamp|"
                    r"дамп\w*|байт\w*|х[еэ]ш\w*|контрольных сумм|таймкод\w*|секундомер\w*|временн\w+ отметк\w*)\b", re.I)
REAL_ADDRESS = re.compile(r"\b(?:ip|mac|host|address|device|адрес\w*|интерфейс\w*|адаптер\w*)\b", re.I)
DIMENSIONS = re.compile(r"\b(?:длин[аыу]|размер\w*|габарит\w*|ширин\w*|dimensions?|measurements?|lengths?|width)\b", re.I)
TECHNICAL = re.compile(r"^\s*(?:mm|мм|cm|см|px|пиксел\w*|inches|millimeters?)\b", re.I)
COORD = re.compile(r"\b(?:координат\w*|gps|широта|долгота|coordinates|latitude|longitude)\b", re.I)
NONCARD = re.compile(r"\b(?:годен до|срок годности|use by|best before|sell by|otp|sms|смс|"
                     r"одноразов\w*|подтверждения|one[ -]time|sim|unlock|разблокировк\w*)\b", re.I)


def unrelated(t, a, b, k):
    left = re.split(r"[;,\n.!|]", t[max(0,a-72):a])[-1]
    if k in {"КАРТА_CVV","КАРТА_PIN","КАРТА_СРОК"}:
        if k == "КАРТА_СРОК" and CARD.search(t[max(0,a-96):a]):
            return False
        if k == "КАРТА_CVV" and t[a:b].isdigit() and not 3 <= b-a <= 4:
            return True
        return NONCARD.search(left) and not re.search(r"\b(?:cvv2?|cvc2?|card pin|пин карты)\b",left,re.I)
    if k == "ГЕОЛОКАЦИЯ":
        return not COORD.search(left) and (DIMENSIONS.search(left) or TECHNICAL.match(t[b:b+25]))
    if k in {"IP", "MAC", "ДОМ_КВАРТИРА"}:
        if k == "ДОМ_КВАРТИРА" and not re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", t[a:b]):
            return False
        # A nearer explicit interface label takes priority over a release header.
        cue = MEMORY if k == "MAC" else VERSION
        return any(not REAL_ADDRESS.search(left[m.end():]) for m in cue.finditer(left))
    return False


def field(caption, shape):
    return re.compile(rf"""\b(?:{caption})[\s»"':=|«—-]{{1,10}}(?P<v>{shape})(?!\w)""", re.I)


FIELDS = (
    ("COOKIE", field(r"cookie (?:сессии|сеанса)|сессионн\w* (?:пар\w*|cookie|куки)|"
                     r"session (?:cookie|key[ -]value pair)", SHAPES["COOKIE"])),
    ("SWIFT", field(r"(?:swift[/ -])?bic(?: code)?", SHAPES["SWIFT"])),
    ("ЭСП", field(r"electronic payment instrument (?:no\.?|id)|wallet (?:id|no\.?)", SHAPES["ЭСП"])),
    ("КАРТА_СРОК", field(r"card (?:ending|expiration|expiry) date(?: shows| reads| is)?", SHAPES["КАРТА_СРОК"])),
    ("ЛОГИН", field(r"(?:имя )?пользовател[ья]|user(?:name)?", r"[\w.-]{2,62}[\w-]")),
)
REPLACE = {"ГЕОЛОКАЦИЯ":{"ГЕОЛОКАЦИЯ"}, "COOKIE":{"ЛОГИН","ТОКЕН","COOKIE"},
           "SWIFT":{"ИНН_ФЛ","ИНН_ЮЛ","БИК"}, "ЭСП":{"ТЕЛЕФОН","ОСАГО"}}


def candidates(t):
    yield from short_codes(t)
    for i, pattern in enumerate(POINTS):
        for m in pattern.finditer(t):
            if float(m[2-i]) <= 90 and float(m[4-i]) <= 180:
                yield *m.span(),"ГЕОЛОКАЦИЯ"
    for kind,pattern in FIELDS:
        for m in pattern.finditer(t):
            v = m["v"]
            if kind == "ЛОГИН" and not (re.search(r"[a-z]", v, re.I) and re.search(r"[\d_.-]", v)
                                        and t[m.end():m.end()+1] != "@"):
                continue
            if kind == "SWIFT" and (not v.isupper() or v.isalpha() and not re.search(r"\b(?:iban|swift|bank|банк\w*)\b", t[max(0,m.start()-110):m.start()],re.I)):
                continue
            yield *m.span("v"),kind


def extend(text, predictions):
    t = text.translate(TRANSLATION)
    result = {(a,b,k) for a,b,k in predictions if not unrelated(t,a,b,k)}
    for a,b,k in candidates(t):
        clashes = {(x,y,z) for x,y,z in result if x < b and y > a}
        if all(a <= x < y <= b and z in REPLACE.get(k,()) for x,y,z in clashes):
            result.difference_update(clashes)
            result.add((a,b,k))
    return result
