"""Contextual place, birth and occupation mentions in original code point offsets."""
import re

import cpu90_answers as answers
import cpu90_context as context
import cpu90_fields as fields
import cpu90_scope as scope
import cpu90_typography as ty
import v3_lexicon as lex


TOWN = rf"(?:{scope.UPPER}'s +)?{scope.TOWN}"
END = r"""(?=[ \t]*(?:$|[\r\n,;|}\]"'»!?)/]|\.(?!\w)))"""
LINK = rf"""(?:{scope.TURN}|[»"']?(?: +(?i:внесли|вписали|перенесите|указали|стоит|записали|is|was))?"""
LINK += r"""(?:[ \t]*(?:[:=→⇒—|?-]|\r?\n)[ \t]*|[ \t]+)[«"'\[]?)"""
LOWER = r"[а-яёa-z][а-яёa-z-]{1,39}(?: +[а-яёa-z][а-яёa-z-]{0,39}){0,6}"
LAND = (r"(?i:мыс|бухта|гора|пик|хребет|плато|остров|озеро|река|пролив|скала|залив|перевал|урочище|"
        r"полуостров|впадина|долина|ущелье|район|край|края|область|станция|водопад|канал|порт)")
PLACE = rf"(?:(?:{LAND}|(?i:деревня|село|пос[её]лок|город|хутор|town of|village of|[гдс]\.|дер\.|пос\.)) +)?{TOWN}"


def after(cue, shape, end=END):
    return re.compile(rf"(?<![\w-])(?i:{cue}){LINK}(?P<value>{shape}){end}")


def before(shape, cue):
    return re.compile(rf"""(?<![\w-])(?P<value>{shape})[\]"»']?[ \t]+(?i:{cue})\b""")


def matches(t, patterns, label):
    for pattern in patterns:
        for m in pattern.finditer(t):
            if ty.eligible(t, m) and not scope.CANCELLED.search(t[max(0, m.start()-36):m.start()]):
                yield *m.span("value"), label


# A date may precede the birth cue, or follow a birthplace. Check complete
# calendar dates, including leap years, before assigning the personal label.
ENGLISH = "january february march april may june july august september october november december".split()
MONTHS = {name: i for source in (ENGLISH, [s[:3] for s in ENGLISH], lex._MONTHS)
          for i, name in enumerate(source, 1)}
MONTH = "(?i:" + "|".join(MONTHS) + ")"
DATE = (rf"(?:{answers.NUM_DATE}|\d{{1,2}} +{MONTH} +\d{{4}}(?: +(?i:года|г\.))?"
        rf"|{MONTH} +\d{{1,2}},? +\d{{4}})")
DATES = (
    after(r"(?:родился|родилась|родились|появил(?:ся|ась) на свет)(?: он[а]?| заявитель(?:ница)?| сотрудник| сотрудница)?"
          r"|рождение|дата рождения(?: участника| владельца| заявителя)?|date[_ ]of[_ ]birth|birth[ _-]?date|born(?: on)?|dob"
          r"|birthday(?: \(incl\. year\))?(?: is recorded as)?"
          rf"|born (?:in|at) {PLACE}\s+on", DATE, rf"(?:{END}|(?= +(?i:в|in|at)\b))"),
    before(DATE, r"(?:он[а]?|человек|заявитель)? *(?:родился|родилась)|относится (?:именно )?к рождению"
           r"|(?:as |under |is )?(?:the )?(?:\w+'s )?(?:date of birth|birth date|dob)"
           r"|(?:describes )?when (?:the )?\w+ was born"),
)
ORIGINS = (
    after(r"родом откуда|откуда (?:вы )?родом|урожен(?:ец|ка)|родной насел[её]нный пункт"
          r"|насел[её]нный пункт рождения|место рождения|birth[ _-]?place(?: as \w+)?|place of birth"
          r"|born (?:in|at)|родил(?:ся|ась|ись) в", PLACE, rf"(?:{END}|(?=\s+on\b))"),
    re.compile(rf"\b(?i:рождение|родился|родилась){LINK}{DATE}, +(?P<value>{PLACE}){END}"),
    before(TOWN, r"as (?:the )?place where (?:s?he|I) was born|under (?:place of birth|birthplace)"),
)


def valid_date(value):
    if re.fullmatch(answers.NUM_DATE, value):
        return answers.valid_date(value)
    first, second, year = value.lower().replace(",", "").split()[:3]
    day, month = (first, second) if first.isdecimal() else (second, first)
    return month in MONTHS and answers.valid_date(f"{year}-{MONTHS[month]}-{day}")


def origins(t):
    for a, b, label in matches(t, DATES, "ДАТА_РОЖДЕНИЯ"):
        if valid_date(t[a:b]):
            yield a, b, label
    yield from matches(t, ORIGINS, "МЕСТО_РОЖДЕНИЯ")


COUNTRIES = (
    after(r"citizen of|nationality(?: of)?|country|страна гражданства|гражданство"
          r"(?: заявителя| клиента| сотрудника| на момент (?:подачи заявления|регистрации))?",
          TOWN, rf"(?:{END}|(?= +since\b))"),
    before(rf"(?!Здесь |Там ){TOWN}", r"[—-] страна (?:получателя|отправителя|проживания)|under country"),
    re.compile(rf"(?m)^(?P<value>{TOWN})(?=, +(?i:postal code|postcode|индекс)\b)"),
    after(r"стран[ау] и регион(?: [а-яё]+){0,4}", TOWN, r"(?=,)"),
)
CITY = (
    after(r"delivery city|city of residence|town|город проживания|город регистрации", PLACE),
    after(r"mailing address [a-z ]{1,40}city of|address in (?:the )?city of", TOWN),
    before(TOWN, r"is (?:now )?the (?:address )?city (?:component|value|in|of)|under (?:city|town)"),
    re.compile(rf"\b(?:ул\.|пер\.|бул\.|наб\.|улица|переулок|бульвар) +{TOWN}, +(?P<value>{TOWN}){END}"),
)
CITY_PREFIX = re.compile(rf"(?<!\w)(?:г\.|город) +{TOWN}(?:{END}|(?= +\())")
ADDRESS = re.compile(r"\b(?:ул\.|улица|дом\b|д\. *\d|аллея|переулок|проспект|кв\.|postal code|индекс|\d{6}\s*/)", re.I)


def countries(t):
    yield from matches(t, COUNTRIES, "СТРАНА")


def cities(t):
    yield from matches(t, CITY, "ГОРОД")
    for m in CITY_PREFIX.finditer(t):
        if ADDRESS.search(t[max(0, m.start()-76):m.end()+76]) and ty.eligible(t, m):
            if not re.search(r"\b(?:род\w+|рожд\w+|born|birth)\b[^;.\n]{0,25}$", t[max(0,m.start()-40):m.start()], re.I):
                yield *m.span(), "ГОРОД"


REGION = (rf"{TOWN} +(?:край|область|округ|район|возвышенность|гряда|долина|плоскогорье|низина|"
          rf"предгорье|перешеек|провинция|губерния|плато|бассейн|полуостров|архипелаг)")
GEOGRAPHY = (
    after(r"место (?:замера|встречи|сбора|наблюдения)|местность|ориентир(?: на карте)?|местное название"
          r"|остановил(?:ись|ся|ась) у|на карте", rf"{LAND} +{TOWN}", rf"(?:{END}|(?= +marked\b))"),
    after(r"we met (?:in|at)|venue (?:is )?(?:somewhere )?(?:near|at|in)|meeting point", TOWN),
    after(r"from|near|at", rf"{TOWN} +(?:Bay|Quay|Island|Point|Peak|Valley|Cove|Harbour|Lake|Cape|Falls|Hill)"),
    before(TOWN, r"is the location of"),
    re.compile(rf"[\[«\"](?P<value>{fields.PHRASE})[\]»\"] +(?i:under (?:current )?location)\b"),
    after(r"can be found (?:at|in)|can be found", r"(?:office|room|studio|building|gate|block) +[A-Z\d]{1,6}"),
    after(r"can be found", r"[a-z]+(?: +[a-z]+){0,2} +(?:room|stairwell|office|hall|entrance|gate|lobby|floor|desk|wing|tunnel|annex|bay|reception)"),
)
LANDSCAPE = re.compile(rf"(?<![\w-])(?!(?i:регион|область|region|province)\b){REGION}{END}")
AREA = re.compile(r"\b(?:регион\w*|область|почтов\w*|адрес|г\.|страна|mailing|postal|region|province|координат\w*|\d{6})", re.I)


def landmarks(t):
    yield from matches(t, GEOGRAPHY, "МЕСТОПОЛОЖЕНИЕ")
    for m in LANDSCAPE.finditer(t):
        if AREA.search(t[max(0,m.start()-88):m.end()+82]) and ty.eligible(t, m):
            yield *m.span(), "МЕСТОПОЛОЖЕНИЕ"


PATRONYMIC = r"[А-ЯЁ][а-яё]+(?:ич(?:а|у|ем|е)?|[еио]вн(?:ой|[аыеу]))"
NAME = rf"{scope.UPPER} +{scope.UPPER} +{PATRONYMIC}"
JOBS = (
    after(r"в штате (?:он|она|я)|работает как|hired (?:as|into the (?:role|position) of)|"
          r"назначен[а]? на должность|employee[ _]position|должность в (?:оферте|штате)", LOWER),
    after(r"должность(?: сотрудника)?|job title", fields.PHRASE, r"(?=[\]|\n])"),
    re.compile(rf"[\[«\"](?P<value>{fields.PHRASE})[\]»\"] +(?i:under (?:employee )?job title)\b"),
    after(r"ходатайство|пропуск|заявление|рекомендация|согласован[оыа]? с|подписан[оыа]?|поручить|письмо от",
          LOWER, rf"(?= +{NAME}\b)"),
    re.compile(rf"\b{NAME} +[—-] +(?P<value>{LOWER}){END}"),
    re.compile(rf"\b{scope.UPPER} +{scope.UPPER}(?: +{scope.UPPER})?, +our +(?P<value>{LOWER}){END}"),
    after(r"штатному|штатной", rf"{LOWER}(?: +[а-яё-]+){{0,3}}", r"(?= (?:поручили|поручено|назначили|выдали)\b)"),
)
SECTORS = (
    after(r"в отрасли|отрасль (?:компании|организации)|направление деятельности|профиль (?:фирмы|компании)"
          r"|бизнес в сфере|чем занимается (?:фирма|компания|предприятие)|industry sector(?= *[:=→—|?-])"
          r"|отрасль (?:указана|записана)(?: полностью)?"
          r"|в какой отрасли(?: [а-яё]+){0,3}|отрасль, инн(?: [а-яё]+){0,3}", fields.PHRASE),
    after(r"(?:фирма|компания|предприятие) занимается", LOWER, r"(?= на коммерческой основе\b)"),
    after(r"(?:отрасль|industry)(?= *[:=→—|?-])", fields.PHRASE, r"(?=[\]»|)\n])"),
    re.compile(rf"[\[«\"](?P<value>{fields.PHRASE})[\]»\"] +(?i:under (?:industry|sector))\b"),
    re.compile(rf"(?i:\bи отрасль){scope.TURN}[^;\n]{{2,100}}; +(?P<value>{LOWER}){END}"),
)
TABLE = re.compile(r"(?m)^(?P<header>[^\n]{0,180}[;|\t](?i:отрасль|industry)[;|\t][^\n]{1,128})\n(?P<row>[^\n]{1,340})")


def jobs(t):
    yield from matches(t, JOBS, "ДОЛЖНОСТЬ")


def sectors(t):
    for a, b, label in matches(t, SECTORS, "ОТРАСЛЬ"):
        if t[a:b].lower() not in {"пропуск", "пусто", "пропущена", "отсутствует", "не задана"}:
            yield a, b, label
    for m in TABLE.finditer(t):
        columns = re.split("[;|\t]", m["header"].lower())
        cells = list(re.finditer("[^;|\t]+", m["row"]))
        if len(columns) == len(cells):
            for name, cell in zip(columns, cells):
                if name in {"industry", "отрасль"} and re.fullmatch(fields.PHRASE, cell[0]):
                    yield m.start("row")+cell.start(), m.start("row")+cell.end(), "ОТРАСЛЬ"


GROUPS = {"origins": origins, "countries": countries, "cities": cities,
          "landmarks": landmarks, "jobs": jobs, "sectors": sectors}
PERSON = {"ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО"}
OVERRIDE = {
    "МЕСТО_РОЖДЕНИЯ": PERSON | {"ГОРОД", "УЛИЦА", "МЕСТОПОЛОЖЕНИЕ", "ОРГАНИЗАЦИЯ"},
    "СТРАНА": PERSON,
    "ГОРОД": PERSON | {"УЛИЦА", "МЕСТО_РОЖДЕНИЯ"},
    "МЕСТОПОЛОЖЕНИЕ": PERSON | {"СТРАНА"},
    "ОТРАСЛЬ": PERSON | {"ДОЛЖНОСТЬ"},
    "ДОЛЖНОСТЬ": PERSON | {"ОТРАСЛЬ"},
}


def candidates(text):
    t = text.translate(ty.TRANSLATION)
    for group, fn in GROUPS.items():
        for a, b, label in fn(t):
            if (not fields.BLANK.fullmatch(t[a:b]) and not answers.MISSING.fullmatch(t[a:b])
                    and context.allowed(t, a, b, label)):
                yield group, (a, b, label)


def apply(text, predictions, proposals, skip=None, replace=True):
    result = set(predictions)
    for group, (a, b, k) in proposals:
        if group == skip:
            continue
        conflicts = {(i, j, label) for i, j, label in result if i < b and j > a}
        if conflicts and not replace:
            continue
        if all((a <= i < j <= b and (label == k or label in OVERRIDE.get(k, ())))
               or (label == k and i == a and j == b+1 and text[b:j] in (")", "]", "»"))
               for i, j, label in conflicts):
            result.difference_update(conflicts)
            result.add((a, b, k))
    return result
