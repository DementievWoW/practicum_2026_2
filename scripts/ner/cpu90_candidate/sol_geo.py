"""Contextual geographic objects and birth localities."""

import re

GEO = "МЕСТОПОЛОЖЕНИЕ"
BIRTH = "МЕСТО_РОЖДЕНИЯ"
PERSON = {"ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО", "ФИО"}
WORD = r"[А-ЯЁA-Z][а-яёa-zА-ЯЁA-Z\u0300-\u036f'-]{1,39}"
NAME = rf"{WORD}(?:[ \t]+(?:(?:of|the|де|на)[ \t]+)?{WORD}){{0,3}}"
LAND = (
    r"мыс|бухта|гора|пик|хребет|плато|остров|озеро|река|пролив|скала|скалы|залив|перевал|урочище|"
    r"полуостров|впадина|долина|ущелье|район|край|область|округ|низина|гряда|бор|лес|роща|холм|уступ|"
    r"плоскогорье|архипелаг|губерния|провинция|водопад|канал|порт|падь|пустошь|"
    r"Bay|Creek|Island|Lake|Peak|Valley|Forest|Cape|Ridge|Harbour|Harbor|Point|Pass|Peninsula|Fjord|Falls|Hill|Province|County|Region|District"
)
SETTLE = r"г\.|д\.|с\.|пос\.|дер\.|ст\.|пгт\.|город|деревня|село|пос[её]лок|хутор|станция|town of|village of"
LANDMARK = rf"(?:(?i:{LAND})[ \t]+{NAME}|{NAME}[ \t]+(?i:{LAND}))"
VALUE = rf"(?:(?i:{SETTLE})[ \t]*{NAME}|{LANDMARK}|{NAME})"
GEO_CUE = (
    r"местоположение|географический объект|наименование местности|местность работ|район расположения объекта|"
    r"место (?:наблюдения|замера|сбора|встречи)|(?:ближайший )?ориентир(?: на карте)?|"
    r"подпись к точке маршрута|точка маршрута|географическая область|"
    r"location|site locality|geographic(?:al)? area|area of operations|survey site|meeting point|(?:nearby )?landmark"
)
BIRTH_CUE = (
    r"место рождения|город рождения|насел[её]нный пункт рождения|место,? где родил(?:ся|ась|ись)(?: заявитель(?:ница)?| сотрудник(?:ница)?)?|"
    r"place of birth|birth[ -]?place|birth locality|town of birth|city of birth|locality of birth"
)
OPEN = r'[«„“"\[]?'
CLOSE = r'[»”"\]]?'
# Field captions may be quoted, may contain a qualifier, or introduce a recorded value.
LINK = (
    rf"{CLOSE}(?:[ \t]+\((?i:[^()\r\n]{{2,35}})\))?"
    r"(?:[ \t]+(?i:(?:внесено|указано|записано|подтверждено|значится|как|сверена запись|запись|значение|"
    r"находится|entered as|recorded as|field reads|on (?:the )?[^:;\n]{1,35}|is|as|reads)))*"
    rf"[ \t]*(?:[:=—–→,?][ \t]*(?i:enter[ \t]+)?|\r?\n[ \t]*|[ \t]+){OPEN}"
)
END = r'(?=[ \t]*(?:$|[\r\n;,.!?|)\]»”"]|\d{2,}|(?i:according to|after|before|during|were|was|on the|at latitude|at longitude)\b))'
REVERSE = rf"{CLOSE}[ \t]*(?:\([ \t]*|(?:[—–-][ \t]*)?(?i:under|for|as|в (?:позиции|графе|поле)|по (?:позиции|реквизиту))[ \t]+{OPEN})"


def field_patterns(cue):
    return [
        ("caption_before", re.compile(rf"(?<!\w)(?i:{cue}){LINK}(?P<value>{VALUE}){END}")),
        ("caption_after", re.compile(rf"(?<![\w-])(?P<value>{VALUE}){REVERSE}(?i:{cue})(?!\w)")),
    ]


GEO_PATTERNS = field_patterns(GEO_CUE) + [
    (
        "map_object",
        re.compile(
            rf"(?i:на карте (?:ищите|найдите) объект с названием|обследовали участок|расположен(?:а|о)? в точке|панорама района|we mapped|please pin|map of|observations at|weather event reported near|made it to|toward)[ \t]+{OPEN}(?P<value>{LANDMARK}){END}"
        ),
    ),
    (
        "survey_response",
        re.compile(
            rf"(?i:где (?:стояли|находились|встречались))\?[ \t\r\n]*[—–-]?[ \t]*{OPEN}(?P<value>{LANDMARK}){END}"
        ),
    ),
]
BIRTH_PATTERNS = field_patterns(BIRTH_CUE) + [
    (
        "birth_narrative",
        re.compile(
            rf"(?i:родом(?: я| он| она)? из(?: насел[её]нного пункта с названием)?|где(?: вы| и когда)? родились|где родил(?:ся|ась)|в строке о рождении указано место|местом (?:моего|его|е[её]) рождения значится|born (?:in|at)|where were you born)[:?]?[ \t\r\n]*[—–-]?[ \t]*{OPEN}(?P<value>{VALUE}){END}"
        ),
    ),
    (
        "birth_after_date",
        re.compile(
            rf"(?i:родивш(?:ийся|аяся)|родил(?:ся|ась)) +\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}} +в +(?P<value>{VALUE}){END}"
        ),
    ),
]
BAD = re.compile(
    r"(?i)^(?:корреспонденции|документов|место(?:положение)?|location|неизвестно|unknown|none|nil|"
    r"unavailable|missing|not specified|отсутствует|не указано|нет|пусто|name|город|область|район)$"
)
NOT_GEO_CONTEXT = re.compile(r"(?i)(?:адрес для вручения письменной|осмотр(?:а)? водительских)\s+$")
PERSON_CUE = re.compile(
    r"(?i)(?:имя|фамилия|отчество|given name|first name|last name|family name|surname|patronymic|middle name)(?: [а-яёa-z']{1,20}){0,4}[ :—–=«»\"()]*$"
)
COORD = re.compile(r"(?i)(?:GPS|координат|latitude|longitude)")
STRUCTURE = re.compile(LANDMARK)
REGION = re.compile(
    r"(?i)\b(?:район|край|область|округ|губерния|провинция|province|county|region|district)\b"
)


def proposals(text):
    for label, patterns in ((BIRTH, BIRTH_PATTERNS), (GEO, GEO_PATTERNS)):
        for path, pattern in patterns:
            for match in pattern.finditer(text):
                a, b = match.span("value")
                value = text[a:b]
                if BAD.fullmatch(value):
                    continue
                # A reverse field begins at a capitalized value, rather than a preceding instruction.
                if path == "caption_after":
                    leading = re.match(
                        r"(?i:указать|указываю|зафиксировать|фиксирую|внести|вношу|recorded|enter|record|listed|shown)(?: +|$)",
                        value,
                    )
                    if leading:
                        a += leading.end()
                        value = text[a:b]
                if not value or BODY_STOP.search(value) or BAD.fullmatch(value):
                    continue
                detail = (
                    "region"
                    if REGION.search(value)
                    else "terrain"
                    if STRUCTURE.fullmatch(value)
                    else "settlement"
                    if re.match(rf"(?i:{SETTLE})", value)
                    else "locality"
                )
                yield (a, b, label), f"{'birth' if label == BIRTH else 'geo'}_{detail}_{path}"


BODY_STOP = re.compile(r"(?i)\b(?:date of birth|place of birth|место рождения|surname|фамилия)\b")

GPS_OBJECT = re.compile(
    rf'(?m)(?:^|[;\n]|[»"])[ \t]*(?P<value>{LANDMARK})(?=[ \t]*(?:[;,|\n]|$|[»".]))'
)


def extend(text, predictions, trace=None):
    result = set(predictions)
    for a, b, k in sorted(result):
        if k not in {GEO, BIRTH}:
            continue
        value = text[a:b]
        if (
            BAD.fullmatch(value)
            or (k == GEO and NOT_GEO_CONTEXT.search(text[max(0, a - 70) : a]))
            or (k == BIRTH and PERSON_CUE.search(text[max(0, a - 78) : a]))
        ):
            result.discard((a, b, k))
    for span, subtype in sorted(
        proposals(text), key=lambda x: (x[0][0], -(x[0][1] - x[0][0]), x[0][2], x[1])
    ):
        a, b, k = span
        if span in result:
            continue
        overlaps = {p for p in result if p[0] < b and p[1] > a}
        replace = {GEO, BIRTH, "ГОРОД"} | PERSON
        if any(not (a <= i < j <= b and t in replace) for i, j, t in overlaps):
            continue
        # A terrain label or explicit birthplace can disambiguate predicted personal names.
        if (
            k == GEO
            and overlaps
            and any(p[2] in PERSON for p in overlaps)
            and not STRUCTURE.fullmatch(text[a:b])
        ):
            continue
        result.difference_update(overlaps)
        result.add(span)
        if trace is not None:
            trace[span] = subtype
    # Coordinates alone do not turn untyped names into places. A nearby
    # geographic feature noun can identify a separately delimited map object.
    coordinates = [(a, b) for a, b, k in result if k == "ГЕОЛОКАЦИЯ"]
    for match in GPS_OBJECT.finditer(text):
        a, b = match.span("value")
        span = a, b, GEO
        if not any(min(abs(a - j), abs(i - b)) <= 100 for i, j in coordinates):
            continue
        if any(i < b and j > a for i, j, _ in result):
            continue
        result.add(span)
        if trace is not None:
            trace[span] = (
                "geo_region_neighbor_coordinates"
                if REGION.search(text[a:b])
                else "geo_terrain_neighbor_coordinates"
            )
    return result
