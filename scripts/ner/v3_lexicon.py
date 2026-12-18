"""Offline Russian context proposals for 15 classes.

The seed/paradigm tables below are independently authored from common Russian
vocabulary and released under CC0-1.0 (https://creativecommons.org/publicdomain/zero/1.0/).
No external dictionary, corpus extraction, model, or runtime download is used.
Only attested stem/ending families are expanded, once at import. This is a
small lookup table, not a morphological analyzer or a complete gazetteer.

Call ``select([*raw, *proposals(text, raw)])`` with ``raw = scan(text)``.
Nothing is installed into the baseline scanner automatically.
"""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import date
import re

from pii_rules import Candidate, SALARY


def _norm(word):
    return word.casefold().replace("ё", "е")


# Suffix sets are for singular case forms only; syncretic forms are stored once.
_ENDINGS = {
    "hard": "_ а у ом е", "hard_e": "_ а у ем е", "soft": "ь я ю ем е", "ий": "ий ия ию ием ии",
    "й": "й я ю ем е", "а": "а ы е у ой ою", "ка": "ка ки ке ку кой кою", "ца": "ца цы це цу цей цею",
    "я": "я и е ю ей ею", "ия": "ия ии ию ией иею", "ие": "ие ия ию ием ии",
    "о": "о а у ом е", "fsoft": "ь и ью", "surname": "_ а у ым е",
    "surname_f": "а ой у ою", "one": "_",
}
_SEEDS = {
    "ДОЛЖНОСТЬ": {
        "hard": "акустик архивист биотехнолог гематолог демограф реставратор иммунолог "
                   "комплаенс-менеджер дефектоскопист инженер аудиолог контролёр регулировщик "
                   "семиотик парфюмер редактор технолог гидротехник океанолог клиницист "
                   "сметчик метролог медиатор эргономист кинолог инспектор",
        "ий": "актуар", "soft": "испытател преподавател изготовител",
        "ца": "монтажни наладчи", "ка": "стажёр",
        "one": "сомелье бариста крупье атташе",
    },
    "ОТРАСЛЬ": {
        "ие": "приборостроен судостроен машиностроен лесовосстановлен проектирован "
              "книгоиздан протезирован страхован недропользован "
              "образован консультирован программирован",
        "ка": "энергети логисти робототехни фармацевти разработ переработ опти",
        "о": "производств пчеловодств рыболовств растениеводств",
        "ия": "металлург полиграф",
        "one": "торговля торговли торговле торговлю торговлей лесная_промышленность "
               "сельское_хозяйство сельского_хозяйства сельским_хозяйством сельском_хозяйстве "
               "лёгкая_промышленность зелёная_энергетика зелёной_энергетики "
               "зелёную_энергетику зелёной_энергетикой",
    },
    "СТРАНА": {
        "hard": "Казахстан Узбекистан Азербайджан Пакистан Судан Непал "
                "Люксембург Вьетнам Сингапур Камерун Тунис Иран Катар",
        "й": "Кита Уругва Парагва", "а": "Канад Куб",
        "ка": "Коста-Ри",
        "ия": "Росси Грузи Герман Франц Бразил Япон Инди Армени Чехи Швейцари "
              "Серби Словени Хорвати Монголи Мавритани Туниси Австрали Эфиопи",
        "fsoft": "Беларус",
        "one": "США ОАЭ Чили Перу Конго Буркина-Фасо "
               "Новая_Зеландия Новой_Зеландии Новую_Зеландию Новой_Зеландией "
               "Российская_Федерация Российской_Федерации Российскую_Федерацию "
               "Российской_Федерацией Южная_Корея Южной_Кореи Южной_Корее "
               "Южную_Корею Южной_Кореей",
    },
    "ГОРОД": {
        "hard": "Гагарин Владивосток Красноярск Советск Кронштадт Мурманск Псков Екатеринбург",
        "soft": "Суздал Ярославл", "fsoft": "Казан Перм Твер",
        "ка": "Наход", "я": "Лобн", "а": "Самар Москв Тул",
        "one": "Сочи Улан-Удэ Великий_Устюг Великого_Устюга Великом_Устюге "
               "Великим_Устюгом Великому_Устюгу Нижний_Новгород Нижнего_Новгорода "
               "Нижнем_Новгороде Нижним_Новгородом Нижнему_Новгороду",
    },
    "МЕСТОПОЛОЖЕНИЕ": {
        "hard": "Татарстан Дагестан Башкортостан", "ия": "Карели Буряти Чуваши Якут",
        "one": "Камчатский_край Камчатском_крае Камчатского_края Ханты-Мансийский_округ",
    },
    "ИМЯ": {
        "hard": "Ратмир Радомир Мстислав Святогор Захар Тихон Платон Мирон",
        "й": "Горде Елисе Ереме", "а": "Мирослав Забав Вер Надежд Роз Любав", "я": "Добрын",
        "ка": "Ни", "ия": "Софи Ксени Евдоки Амали", "fsoft": "Любов",
        "one": "Павел Павла Павлу Павлом Павле Лев Льва Льву Львом Льве",
    },
    "ФАМИЛИЯ": {
        "surname": "Гагарин Королёв Крылов Ломоносов Морозов Соколов Васнецов Громов",
        "surname_f": "Гагарин Королёв Крылов Ломоносов Морозов Соколов Васнецов Громов",
        "one": "Ким Кима Киму Кимом Киме Бондаренко Шевченко Зощенко",
    },
    "ОТЧЕСТВО": {
        "hard": "Ильич Кузьмич Фомич", "hard_e": "Львович Саввич Артемьевич Семёнович",
        "а": "Ильиничн Кузьминичн Львовн Саввичн Фоминичн Артемьевн Семёновн",
    },
}


def _compile_lexicon():
    index = {}
    for kind, paradigms in _SEEDS.items():
        for paradigm, stems in paradigms.items():
            for stem in stems.split():
                for ending in _ENDINGS[paradigm].split():
                    words = tuple(_norm(stem + ending.replace("_", "")).split("_"))
                    index.setdefault(words[0], set()).add((words, kind))
    return {first: tuple(sorted(entries, key=lambda x: (-len(x[0]), x)))
            for first, entries in index.items()}


_INDEX = _compile_lexicon()
_WORD = re.compile(r"(?<![\w\-‑])[а-яё]+(?:[-‑][а-яё]+)*(?![\w\-‑])", re.IGNORECASE)
_SPACE = r"[ \t\u00a0]"
_S = _SPACE + "+"
_EXPLICIT = rf"{_SPACE}*[:=\u2014\u2013]{_SPACE}*"
_SEP = rf"(?:{_EXPLICIT}|{_S})"
_TERM = re.compile(rf"{_SPACE}*(?:\Z|[\r\n,;|!?…)]|\.(?![\w./]))")
_END = rf"(?=(?:{_TERM.pattern}))"
_CAP = r"[А-ЯЁ][а-яё]+(?:[-‑][А-ЯЁа-яё][а-яё]+)*"
_CITY = r"город(?:е|а|ом)?|г\."
_QUOTED = r'(?:«[^«»\r\n]{2,80}»|"[^"\r\n]{2,80}")'
_SETTLEMENT = rf"{_CITY}|сел[оае]|деревн(?:я|е|и)|пос[её]л(?:ок|ке|ка)|станиц[аеы]"
_STREET = r"улиц[аеуы]|проспект[ае]?|проезд[ае]?|переул(?:ок|ке|ка)|бульвар[ае]?|набережн(?:ая|ой)|ул\."
_CITY_POSTCODE = re.compile(rf"(?<![\w-])(?P<value>(?i:{_CITY}){_S}{_CAP}(?:{_S}{_CAP})?)"
                            rf"(?={_SPACE}*\({_SPACE}*[0-9]{{6}}\){_SPACE}*,{_SPACE}*(?i:{_STREET}){_S})")
_BIRTH = r"(?:родил(?:ся|ась)|рожд[её]н[а]?|появил(?:ся|ась) на свет)"

# Cues end immediately before a lookup hit. Only specific person/location cues
# may turn a proper-name homograph into a proposal for publication.
_CUES = {
    "ДОЛЖНОСТЬ": r"работа(?:ю|ет|л[а]?)|труд(?:ится|ился|илась)|служ(?:ит|ил[а]?)|в должности|по специальности|должность|профессия",
    "ОТРАСЛЬ": r"отрасль(?: экономики)?|сфера(?: деятельности)?|сектор экономики|работает в отрасли|занимается",
    "СТРАНА": r"гражданств[оа]|стран[аеы](?: проживания| рождения| в профиле)?|граждан(?:ин|ка)|урожен(?:ец|ка) страны",
    "ГОРОД": r"город(?: проживания| регистрации)|(?:жив[её]т|прожива(?:ет|ю)|зарегистрирован[а]?) в",
    "МЕСТОПОЛОЖЕНИЕ": r"регион(?: проживания| регистрации)?|субъект РФ|местонахождение|прописан[а]? в",
    "МЕСТО_РОЖДЕНИЯ": rf"{_BIRTH} (?:в|на)|место рождения|насел[её]нный пункт рождения|урожен(?:ец|ка)",
    "ИМЯ": r"имя(?: сотрудника| клиента| заявителя)?|(?:его|е[ё]|меня) зовут|по имени",
    "ФАМИЛИЯ": r"фамили(?:я|ей|ю)|по фамилии",
    "ОТЧЕСТВО": r"отчество|по отчеству",
}
_LEFT = {kind: re.compile(rf"(?<![\w-])(?i:{cue}){_SEP}\Z") for kind, cue in _CUES.items()}
_MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
_BIRTH_DATE = rf"(?P<day>[0-9]{{1,2}}){_S}(?P<month>(?i:{'|'.join(_MONTHS)})){_S}(?P<year>[0-9]{{4}})(?:{_S}(?i:года|г\.))?"


def _rule(cue, value, *, sep=_SEP, end=_END):
    return re.compile(rf"(?<![\w-])(?i:{cue}){sep}(?P<value>{value}){end}")


_STRUCTURED = (
    ("СТРАНА", _rule(_CUES["СТРАНА"], rf"(?i:республик(?:а|и|у|е|ой|ою)){_S}{_CAP}(?:{_S}{_CAP})?")),
    ("ГОРОД", _rule(r"адрес(?: проживания| регистрации| доставки)?|(?:жив[её]т|проживает) в",
                    rf"(?i:{_CITY}){_S}{_CAP}(?:{_S}{_CAP})?",
                    end=rf"(?={_SPACE}*(?:\({_SPACE}*[0-9]{{6}}\)|{_TERM.pattern}))")),
    ("ГОРОД", _CITY_POSTCODE),
    ("МЕСТО_РОЖДЕНИЯ", _rule(_CUES["МЕСТО_РОЖДЕНИЯ"], rf"(?i:{_SETTLEMENT}){_S}{_CAP}(?:{_S}{_CAP})?")),
    ("МЕСТОПОЛОЖЕНИЕ", _rule(r"ориентир|местонахождение|место встречи", rf"(?i:у|около|возле|за){_S}"
                            rf"(?i:станции|остановки|вокзал(?:а|ом)|павильон(?:а|ом)){_S}{_CAP}(?:{_S}{_CAP})?")),
    ("УЛИЦА", _rule(r"адрес(?: доставки| регистрации)?|зарегистрирован[а]? на|проживает на",
                    rf"(?i:{_STREET}){_S}(?:(?i:имени){_S})?(?:{_CAP}{_S}){{0,2}}{_CAP}")),
    ("ОРГАНИЗАЦИЯ", _rule(r"работает в|место работы|у работодателя|работодатель",
                          rf"(?:ГБУЗ|ФГБУ|МБУ|ГБУ|МБОУ|ФГАОУ|ФГБОУ){_S}{_QUOTED}", end=r"(?![\w-])")),
    ("БАНК", _rule(r"обслуживается в|обслуживание в|перевод в|сч[её]т открыт в",
                   rf"(?i:банке|кредитной организации){_S}{_QUOTED}", end=r"(?![\w-])")),
    ("ПАСПОРТ_КЕМ_ВЫДАН", _rule(r"паспорт (?:был )?выдан|кем выдан паспорт|орган выдачи паспорта|issuing authority",
                               rf"(?i:паспортным бюро|отделом МВД|территориальным отделом МВД|управлением МВД)"
                               rf"{_S}(?:(?i:района|округа|по городу|управления округа){_S})?{_CAP}(?:{_S}{_CAP})?")),
    ("ДАТА_РОЖДЕНИЯ", _rule(rf"{_BIRTH}|дата рождения|число рождения", _BIRTH_DATE)),
    ("ЗАРПЛАТА", _rule(r"трудовой заработок|ежемесячное вознаграждение|зарабатыва(?:ет|ю|л[а]?)|"
                       r"на руки получает|оплата по трудовому договору", f"(?i:{SALARY.pattern})")),
)

_QUOTED_TITLES = {
    "ДОЛЖНОСТЬ": _rule(r"в должности|по специальности|должность|профессия", _QUOTED, end=r"(?![\w-])"),
    "ОТРАСЛЬ": _rule(r"отрасль(?: экономики)?|сфера(?: деятельности)?|сектор экономики", _QUOTED, end=r"(?![\w-])"),
}
_ROLE_CUE = re.compile(rf"(?<![\w-])(?i:работа(?:ю|ет|л[а]?)|труд(?:ится|ился|илась)|служ(?:ит|ил[а]?)){_S}\Z")
_FEM_INSTRUMENTAL = ("кой", "кою", "цей", "цею")
_JOB_INSTRUMENTAL = ("ом", "ем", *_FEM_INSTRUMENTAL)
_CITY_FIELD = re.compile(rf"(?<![\w-])(?i:город){_EXPLICIT}\Z")
_INDUSTRY_VERB = re.compile(rf"(?i)занимается{_S}\Z")
_JOB_MODIFIER = re.compile(r"(?:старш|младш|ведущ)(?:ий|им|ая|ей)|главн(?:ый|ым|ая|ой)")
_PROPER = frozenset({"СТРАНА", "ГОРОД", "МЕСТОПОЛОЖЕНИЕ", "ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО"})


def proposals(text: str, raw: Sequence[Candidate]) -> Iterable[Candidate]:
    """Yield new candidates in span order without mutating ``raw``.

    Offsets index the original text. A known form without a strong cue or a
    complete boundary is a hint, as is new evidence conflicting with a published
    span. Unpublished raw spans neither block nor deduplicate evidence.
    """
    found = {}
    occupied = bytearray(len(text))
    published = set()
    for item in raw:
        if item.publish:
            published.add((item.start, item.end, item.type))
            occupied[item.start:item.end] = b"\x01" * (item.end - item.start)

    def add(start, end, kind, evidence, strong):
        key = (start, end, kind)
        if key in published:
            return
        publish = strong and not any(occupied[start:end])
        item = Candidate(start, end, kind, "v3lex." + evidence,
                         anchor="context" if strong else "", publish=publish)
        old = found.get(key)
        if old is None or (item.publish, item.anchor) > (old.publish, old.anchor):
            found[key] = item

    tokens = list(_WORD.finditer(text))
    normalized = [_norm(token[0]).replace("‑", "-") for token in tokens]
    for i, token in enumerate(tokens):
        entries = _INDEX.get(normalized[i])
        if not entries:
            continue
        before = text[max(0, token.start() - 100):token.start()]
        for words, kind in entries:
            stop = i + len(words)
            if tuple(normalized[i:stop]) != words or any(
                not re.fullmatch(_S, text[tokens[j - 1].end():tokens[j].start()])
                for j in range(i + 1, stop)
            ):
                continue
            if kind in _PROPER and not token[0][0].isupper():
                continue
            start = token.start()
            cue_text = before
            modifier = None
            if kind == "ДОЛЖНОСТЬ" and i and re.fullmatch(_S, text[tokens[i - 1].end():start]):
                modifier = _JOB_MODIFIER.fullmatch(normalized[i - 1])
                if modifier:
                    start = tokens[i - 1].start()
                    cue_text = text[max(0, start - 100):start]
            end = tokens[stop - 1].end()
            if kind == "ГОРОД" and _LEFT["МЕСТО_РОЖДЕНИЯ"].search(before):
                kind = "МЕСТО_РОЖДЕНИЯ"
            strong = bool(_LEFT[kind].search(cue_text) and _TERM.match(text, end))
            if kind == "ГОРОД" and not strong:
                strong = bool(_CITY_FIELD.search(before) and _TERM.match(text, end))
            if kind == "ДОЛЖНОСТЬ" and _ROLE_CUE.search(cue_text):
                strong = strong and words[-1].endswith(_JOB_INSTRUMENTAL)
                if modifier:
                    strong = strong and modifier[0].endswith(
                        ("ой", "ей") if words[-1].endswith(_FEM_INSTRUMENTAL) else ("им", "ым")
                    )
            if kind == "ОТРАСЛЬ" and _INDUSTRY_VERB.search(before):
                strong = strong and words[-1].endswith(("ием", "ством", "кой", "лей"))
            add(start, end, kind, "form", strong)

    for kind, regex in _QUOTED_TITLES.items():
        for hit in regex.finditer(text):
            start, end = hit.span("value")
            value = text[start + 1:end - 1]
            words = value.split()
            if 1 <= len(words) <= 6 and all(_WORD.fullmatch(word) for word in words):
                head = _norm(words[0]).replace("‑", "-")
                if any(types == kind and forms == (head,) for forms, types in _INDEX.get(head, ())):
                    add(start + 1, end - 1, kind, "quoted", True)

    for kind, regex in _STRUCTURED:
        for hit in regex.finditer(text):
            start, end = hit.span("value")
            if kind == "ДАТА_РОЖДЕНИЯ":
                try:
                    date(int(hit["year"]), _MONTHS.index(hit["month"].lower()) + 1, int(hit["day"]))
                except ValueError:
                    continue
            add(start, start + len(text[start:end].rstrip()), kind, "structure", True)

    # Prefer the enclosing, complete contextual span to a nested lookup match.
    for item in sorted(found.values(), key=lambda c: (-(c.end - c.start), c.start, c.type)):
        if item.publish:
            if any(occupied[item.start:item.end]):
                found[item.start, item.end, item.type] = replace(item, publish=False)
            else:
                occupied[item.start:item.end] = b"\x01" * (item.end - item.start)
    yield from (found[key] for key in sorted(found))
