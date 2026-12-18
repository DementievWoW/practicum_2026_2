"""Experimental local RU/EN field reader on original code point offsets.

No document IDs, model predictions, reference values or training data are used
to propose fields. An explicit separator and a compatible value are required.
"""
import re


# Long alternatives are tried first. Optional suffixes describe the owner of a field.
CAPTIONS = {
    "ГЕОЛОКАЦИЯ": r"(?:гео|gps(?: |-)?)?координаты(?: местоположения)?|(?:geo(?:graphic)? |gps )?coordinates|широта и долгота",
    "МЕСТО_РОЖДЕНИЯ": r"место рождения|place of birth|birth ?place",
    "МЕСТОПОЛОЖЕНИЕ": r"(?:регион|область|местоположение)(?: проживания| пребывания| регистрации)?|(?:home )?region(?: of residence)?|location",
    "ГОРОД": r"город(?: в адресе| проживания| регистрации)?|(?:address |home )?city|town",
    "СТРАНА": r"страна(?: проживания| рождения| регистрации)?|гражданство|country(?: of residence)?|citizenship",
    "УЛИЦА": r"улица(?: в адресе)?|(?:address )?street(?: name)?",
    "ДОМ_КВАРТИРА": r"дом(?: и |/)квартира|(?:house|building) and (?:apartment|unit)",
    "ИНДЕКС": r"(?:почтовый )?индекс|postal code|zip(?: code)?|postcode",
    "ПАСПОРТ_КЕМ_ВЫДАН": r"кем выдан(?: паспорт(?: рф)?)?|паспорт(?: рф)? выдан|орган выдачи паспорта|passport (?:issuing authority|issued by|issuer)",
    "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": r"код подразделения(?: паспорта(?: рф)?)?|passport (?:division|department|subdivision) code",
    "ПАСПОРТ_СЕРИЯ": r"серия паспорта(?: рф)?|паспорт(?: рф)? серия|(?:russian )?passport series",
    "ПАСПОРТ_НОМЕР": r"номер паспорта(?: рф)?|паспорт(?: рф)? номер|(?:russian )?passport number",
    "ВУ_СЕРИЯ": r"серия (?:ву|водительского удостоверения|прав)|(?:driving|driver'?s?) licen[cs]e series",
    "ВУ_НОМЕР": r"номер (?:ву|водительского удостоверения|прав)|(?:driving|driver'?s?) licen[cs]e number",
    "ПТС": r"(?:бумажный )?птс|(?:paper )?vehicle (?:passport|title)(?: series and number)?",
    "ОСАГО": r"(?:полис )?осаго|osago(?: policy)?",
    "ГОСНОМЕР": r"регистрационный знак|госномер|licen[cs]e plate",
    "ЭСП": r"номер (?:электронного кошелька|эсп)|electronic payment instrument number|wallet number",
    "КАРТА_CVV": r"(?:код )?(?:cvv2?|cvc2?)(?: (?:банковской )?карты)?|card (?:cvv2?|cvc2?)",
    "КАРТА_СРОК": r"срок (?:действия )?(?:банковской )?карты|card expir(?:y|ation)(?: date)?|valid thru",
    "SWIFT": r"swift(?: банка|(?:-| )code)?|bank swift",
    "БАНК": r"(?:название|наименование) банка|банк|bank(?: name)?",
    "ТОКЕН": r"(?:токен|ключ) доступа(?: api)?|(?:api )?access token|api(?: |-)?key|session token",
    "COOKIE": r"(?:session )?cookie(?: сессии)?",
    "ОТРАСЛЬ": r"отрасль(?: компании| организации)?|сфера деятельности|(?:company )?industry",
    "ДОЛЖНОСТЬ": r"должность(?: сотрудника)?|job title|job position",
    "ФАМИЛИЯ": r"фамилия(?: сотрудника| клиента| заявителя)?|surname|last name|family name",
    "ИМЯ": r"имя(?: сотрудника| клиента| заявителя)?|given name|first name",
    "ОТЧЕСТВО": r"отчество|patronymic",
}
KEY = re.compile(
    r"(?<![\w-])(?:" + "|".join(f"(?P<f{i}>{s})" for i, s in enumerate(CAPTIONS.values()))
    .replace(" ", r"[ \t_\u00a0]+") + r""")(?:["'»])?[ \t]*(?:[:=→⇒—–]|\->|\t)[ \t]*""",
    re.I,
)
KINDS = tuple(CAPTIONS)
NEGATIVE = re.compile(r"(?:\bне|\bбез|\bnot(?: a| the)?|\bno|\bневерный|\bпример)\s+$", re.I)
BLANK = re.compile(r"(?:нет|не (?:указан\w*|заполнен\w*|извест\w*)|отсутствует|неизвест\w*|null|unknown|none|empty|missing|n/?a|redacted|xxx+|test)", re.I)
WRAP = {'"': '"', "'": "'", "«": "»", "“": "”", "[": "]"}
END = r"""(?=$|[\r\n,;|}\]"'»”!?]|\.(?!\w)|[ \t]+(?:$|[\r\n,;|]))"""
# All multiword patterns have finite bounds. Periods are allowed in abbreviations.
WORD = r"[^\W\d_][\w'’\-]{0,48}"
PHRASE = rf"{WORD}(?:[ \t]+{WORD}){{0,6}}"
PLACE = rf"(?:(?:г|пос|дер|с)\.[ \t]*)?{PHRASE}"
COORD = (r"(?P<lat>[+-]?\d{1,2}[.,]\d{2,9})°?(?:[ \t]*[NS])?"
         r"[ \t]*[,;][ \t]*(?P<lon>[+-]?\d{1,3}[.,]\d{2,9})°?(?:[ \t]*[EW])?")
SHAPES = {
    **dict.fromkeys(("ГОРОД", "МЕСТО_РОЖДЕНИЯ", "МЕСТОПОЛОЖЕНИЕ", "СТРАНА"), PLACE),
    **dict.fromkeys(("ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО"), WORD),
    "ГЕОЛОКАЦИЯ": COORD,
    "УЛИЦА": rf"(?:(?:ул|пр|пер|наб)\.[ \t]*)?{PHRASE}",
    "ДОМ_КВАРТИРА": r"(?:building|house|д\.?|дом) *\d+[а-яa-z]?(?:,? *(?:unit|apt\.?|apartment|кв\.?|квартира|корп\.?) *\d+[а-яa-z]?){1,3}",
    "ИНДЕКС": r"\d{5,6}(?:-\d{4})?",
    "ПАСПОРТ_СЕРИЯ": r"\d{2} *\d{2}",
    "ПАСПОРТ_НОМЕР": r"\d{6}",
    "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ": r"\d{3}[- ]?\d{3}",
    "ПАСПОРТ_КЕМ_ВЫДАН": r"(?:[^\W\d_][\w-]*\.? |№ ){0,14}[\w-]+",
    "ВУ_СЕРИЯ": r"\d{2} *[a-zа-яё0-9]{2}",
    "ВУ_НОМЕР": r"\d{6}",
    "ПТС": r"(?:\d{2} *[a-zа-яё]{2} *\d{6}|\d{15})",
    "ОСАГО": r"[а-яёa-z]{3}[- ]?\d{10}",
    "ГОСНОМЕР": r"[а-яa-z] *\d{3} *[а-яa-z]{2} *\d{2,3}",
    "ЭСП": r"\d{3}[- ]?\d{9,10}",
    "КАРТА_CVV": r"\d{3,4}",
    "КАРТА_СРОК": r"(?:0[1-9]|1[0-2]) *[/.-] *(?:20)?\d{2}",
    "SWIFT": r"[a-z]{6}[a-z0-9]{2}(?:[a-z0-9]{3})?",
    "БАНК": rf'(?:{WORD} ){{1,3}}(?:«[^«»\r\n]{{2,80}}»|"[^"\r\n]{{2,80}}")|{PHRASE}',
    "ТОКЕН": r"[\w~+/-][\w~+./=-]{7,510}[\w~+/=-]",
    "COOKIE": r"[\w.-]{1,60}=[\w~+/=-][\w~+./=-]{2,510}[\w~+/=-]",
    "ДОЛЖНОСТЬ": PHRASE,
    "ОТРАСЛЬ": PHRASE,
}
VALUES = {k: re.compile("(?:" + expr + ")" + END, re.I) for k, expr in SHAPES.items()}
REPLACE = {
    "ГОРОД": {"СТРАНА", "ИМЯ", "ФАМИЛИЯ", "МЕСТОПОЛОЖЕНИЕ"},
    "МЕСТОПОЛОЖЕНИЕ": {"ГОРОД", "СТРАНА", "ИМЯ", "ФАМИЛИЯ"},
    "МЕСТО_РОЖДЕНИЯ": {"ГОРОД", "СТРАНА", "МЕСТОПОЛОЖЕНИЕ", "ИМЯ", "ФАМИЛИЯ"},
    "БАНК": {"ФАМИЛИЯ", "ИМЯ", "ОРГАНИЗАЦИЯ"},
    "ТОКЕН": {"ЛОГИН"},
    "ПАСПОРТ_КЕМ_ВЫДАН": {"ОРГАНИЗАЦИЯ", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ", "СТРАНА"},
}


def proposals(text):
    for hit in KEY.finditer(text):
        if NEGATIVE.search(text[max(0, hit.start() - 24):hit.start()]):
            continue
        kind = KINDS[hit.lastindex - 1]
        close = WRAP.get(text[hit.end():hit.end() + 1])
        start = hit.end() + int(close is not None)
        value = VALUES[kind].match(text, start)
        if not value or (close and not text.startswith(close, value.end())):
            continue
        if BLANK.fullmatch(value[0]) or len(value[0]) < 2:
            continue
        if kind == "ГЕОЛОКАЦИЯ" and any(
                abs(float(value[key].replace(",", "."))) > limit
                for key, limit in (("lat", 90), ("lon", 180))):
            continue
        if kind == "ТОКЕН" and value[0].isalpha():
            continue
        yield start, value.end(), kind


def variants(text, baseline):
    added, repaired = set(baseline), set(baseline)
    for proposal in proposals(text):
        a, b, label = proposal
        conflicts = {(x, y, k) for x, y, k in repaired if a < y and x < b}
        if not conflicts:
            added.add(proposal)
            repaired.add(proposal)
        elif all(a <= x < y <= b and (k == label or k in REPLACE.get(label, ()))
                 for x, y, k in conflicts):
            repaired.difference_update(conflicts)
            repaired.add(proposal)
    return {"v6": baseline, "add": added, "repair": repaired}
