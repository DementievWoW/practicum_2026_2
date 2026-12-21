"""Explicit human-name and birth-date cues, with local span correction."""

import datetime
import re

import pii_names

NAME_TYPES = {"ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО"}
BIRTH = "ДАТА_РОЖДЕНИЯ"
H = r"[ \t\u00a0]"
ROLE = (
    r"(?:физического лица|заявител[яьи]|сотрудника|работника|представителя|"
    r"клиента|пассажира|пациента|держателя|владельца|гражданина|реб[её]нка|"
    r"получателя|лица|субъекта|участника|родителя)"
)
EN_ROLE = r"(?:applicant|employee|representative|customer|client|holder|patient|passenger|person|child|recipient|individual)"
RU_END = rf"(?:{H}+{ROLE})?"
EN_START = rf"(?:(?:the{H}+)?{EN_ROLE}['’]s{H}+)?"
EN_END = rf"(?:{H}+of{H}+(?:the{H}+)?{EN_ROLE})?"
LABELS = {
    "ФАМИЛИЯ": rf"(?:фамили(?:я|ю|и)|фамильное имя){RU_END}|{EN_START}(?:surname|last[ _-]name|family[ _-]name){EN_END}",
    "ОТЧЕСТВО": rf"(?:полное{H}+)?отчеств[оау]{RU_END}|{EN_START}(?:declared{H}+)?(?:patronymic|middle[ _-]name){EN_END}",
    "ИМЯ": rf"(?:личное{H}+)?имя{RU_END}|(?:меня|его|е[её]|их){H}+зовут|{EN_START}(?:first[ _-]name|given[ _-]name|personal[ _-]name){EN_END}",
    BIRTH: rf"(?:полная{H}+)?дата{H}+рождения{RU_END}|день{H}+рождения{RU_END}|число,?{H}+месяц{H}+и{H}+год{H}+рождения{RU_END}|родил(?:ся|ась)|рожд[её]н[а]?|появил(?:ся|ась){H}+на{H}+свет|{EN_START}(?:date[ _-]of[ _-]birth|birth[ _-]date|day,?{H}+month{H}+and{H}+year{H}+of{H}+birth|birthday|dob|born(?:{H}+on)?){EN_END}",
}
FULL_LABEL = rf"ФИО|фамилия{H}+имя{H}+отчество|полное{H}+имя{RU_END}|{EN_START}full[ _-]name{EN_END}|подпись{RU_END}|signature{EN_END}"
OPEN = r'["«„“‘\']?'
CLOSE = r'["»”’\']?'
# Form delimiters, reported field values, and question/answer layouts.
GAP = rf"{H}*{CLOSE}{H}*(?:\({H}*(?i:заполненное поле|filled field){H}*\){H}*)?(?:[:=—–→|\-]{H}*|\?{H}*\n{H}*[-—–]?{H}*|\n{H}*|(?i:,?{H}*(?:enter|is|was|записан[оа]|внесен[оа]|внесён[оа]|значение|указан[оа]|запись|сверена запись|подтверждено)){H}+|{H}+)?{OPEN}{H}*"
SUFFIX = rf"{H}*{CLOSE}{H}*(?:\({H}*{OPEN}|(?i:{H}+(?:for|under|в позиции|в графе|в поле|в строке|по графе|по полю)){H}+{OPEN}|\[{H}*{OPEN})"
NAME = (
    r"(?:[A-ZА-ЯЁ][a-zа-яёA-ZА-ЯЁÀ-ÖØ-öø-ÿ]{1,}(?:[-’'][A-Za-zА-Яа-яЁёÀ-ÖØ-öø-ÿ]{2,})*|[A-ZА-ЯЁ]\.)"
)
TERM = r"(?![\w@'’\-])"
MONTH_NAMES = (
    "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split(),
    "january february march april may june july august september october november december".split(),
)
MONTHS = {m: i + 1 for group in MONTH_NAMES for i, m in enumerate(group)}
MONTHS.update({m[:3]: i + 1 for i, m in enumerate(MONTH_NAMES[1])})
MONTH = "(?i:" + "|".join(sorted(MONTHS, key=len, reverse=True)) + ")"
DATE = rf"(?:(?:\d{{4}}[-./]\d{{1,2}}[-./]\d{{1,2}}|\d{{1,2}}[-./]\d{{1,2}}[-./]\d{{4}})|\d{{1,2}}{H}+{MONTH}{H}+\d{{4}}(?:{H}+(?i:года|г\.))?|{MONTH}{H}+\d{{1,2}}(?:st|nd|rd|th)?,?{H}+\d{{4}})"
INVALID_NAME = {
    s.casefold()
    for s in (
        "Имя Фамилия Отчество ФИО Name Surname Patronymic First Last Given Personal Middle "
        "Date Birth Дата Рождения Указать Указываю Зафиксировать Внести Вношу Записать "
        "Запись Сведения Номер Город Страна Место Регион Республика Область Адрес Улица "
        "Street Road Avenue City Country State Region Password Login Username Token Access "
        "Unknown None Null No Missing Unspecified Неизвестно Пропуск Нет Тест Sample Test "
        "Form Field Entry Applicant Employee Representative"
    ).split()
}
NEGATIVE_LABEL = (
    r"(?i:имя пользователя|имя уч[её]тной записи|уч[её]тная запись|логин|"
    r"пароль|токен|город(?: рождения| проживания)?|место(?:, где родил\w+[^:;\n]{0,35}| рождения| проживания)|"
    r"страна(?: гражданства)?|гражданство|государство(?:, гражданином которого является(?: заявитель)?| гражданской принадлежности| гражданства)?|регион|улица|насел[её]нный пункт(?: рождения)?|"
    r"username|user name|login|password|token|access key|birthplace|place of birth|"
    r"birth locality|town of birth|city|country(?: of citizenship)?|nationality|citizenship|(?:recipient['’]s )?street(?: address)?|site locality|geographic(?:al)? area|area of operations|credit institution name)"
)
NEGATION = re.compile(
    r"(?i)(?:\bне|\bбез|\bnot|\bno|зач[её]ркнут\w*|вычеркнут\w*|пример|sample)\s+(?:[«'\"‘“]\s*)?$"
)


def _forms(label, value):
    before = re.compile(rf"(?<![\w-])(?i:{label})(?![\w-]){GAP}(?P<value>{value}){TERM}")
    after = re.compile(rf"(?<![\w@'’\-])(?P<value>{value}){TERM}{SUFFIX}(?i:{label})(?![\w-])")
    return before, after


RULES = {kind: _forms(label, DATE if kind == BIRTH else NAME) for kind, label in LABELS.items()}
FULL_RULES = _forms(FULL_LABEL, rf"{NAME}(?:(?:{H}+|(?<=\.)){NAME}){{1,2}}")
NEG_RULES = _forms(NEGATIVE_LABEL, rf"{NAME}(?:{H}+{NAME}){{0,3}}")


def _valid_date(value):
    numeric = re.fullmatch(r"(\d{1,4})([-./])(\d{1,2})\2(\d{1,4})", value)
    dates = []
    if numeric:
        x, _, y, z = numeric.groups()
        if len(x) == 4:
            dates.append((int(x), int(y), int(z)))
        elif len(z) == 4:
            dates.extend(((int(z), int(y), int(x)), (int(z), int(x), int(y))))
    else:
        words = re.sub(r"(?i)(?<=\d)(?:st|nd|rd|th)\b|[,]", "", value).casefold().split()
        if len(words) >= 3:
            try:
                if words[0].isdigit():
                    dates.append((int(words[2]), MONTHS[words[1]], int(words[0])))
                else:
                    dates.append((int(words[2]), MONTHS[words[0]], int(words[1])))
            except (KeyError, ValueError):
                return False
    for year, month, day in dates:
        try:
            datetime.date(year, month, day)
            if 1850 <= year <= 2099:
                return True
        except ValueError:
            pass
    return False


def _valid_name(value):
    return value.casefold() not in INVALID_NAME and not any(
        value.casefold() == x.casefold() for x in pii_names.PLACE_MARKERS
    )


def _valid_match(text, match, side):
    a, b = match.span("value")
    if side == 0:
        lead = text[max(0, match.start() - 35) : match.start()]
        # Exclude attribute names, column headers and dialog speaker roles.
        if "<" in lead and lead.rfind("<") > lead.rfind(">"):
            return False
        if "\n" in text[match.start() : a]:
            prior = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
            if ";" in prior or '","' in prior or "\t" in prior:
                return False
            if re.match(
                r"(?i)(?:[AА]\.|(?:ответ|мой ответ|абонент|оператор|reply|answer|caller)\s*:)",
                text[a : a + 24],
            ):
                return False
        if NEGATION.search(lead):
            return False
        # The generic Russian word "имя" also heads account field labels.
        if re.match(
            r"(?i)\s*(?:пользователя|уч[её]тной записи|города|организации|файла)\b",
            text[b : b + 35],
        ):
            return False
    return True


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _negative_names(text):
    spans = set()
    for rule in NEG_RULES:
        spans.update(m.span("value") for m in rule.finditer(text))
    spans.update(m.span() for m in re.finditer(r"(?i)\bвида(?=\s+на\s+жительство\b)", text))
    for m in re.finditer(
        r"(?i)\b(?:указать|указываю|зафиксировать|вношу|внести)(?=\s+[А-ЯЁA-Z][\w-]+(?:\s*\(|\s+в\s+))",
        text,
    ):
        spans.add(m.span())
    return spans


def _full_names(text):
    for side, rule in enumerate(FULL_RULES):
        for m in rule.finditer(text):
            if not _valid_match(text, m, side):
                continue
            a, b = m.span("value")
            tokens = list(re.finditer(NAME, text[a:b]))
            if not all(_valid_name(t[0]) for t in tokens):
                continue
            parts = [
                (a + t.start(), a + t.end(), t[0], "initial" if t[0].endswith(".") else "word")
                for t in tokens
            ]
            if re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ.'’ -]+", text[a:b]):
                if len(parts) == 2:
                    labels = ("ИМЯ", "ФАМИЛИЯ")
                elif all(t[3] == "word" for t in parts):
                    labels = ("ИМЯ", "ОТЧЕСТВО", "ФАМИЛИЯ")
                else:
                    labels = ("ИМЯ", "ОТЧЕСТВО", "ФАМИЛИЯ")
                result = [(*p[:2], k) for p, k in zip(parts, labels)]
            else:
                result = pii_names.assign(parts, anchored=True)
            for span in result:
                yield (
                    span,
                    "full_name_initials"
                    if any(p[3] == "initial" for p in parts)
                    else "full_name_fields",
                )


def extend(text, predictions, trace=None):
    result = set(predictions)
    neg = _negative_names(text)
    for span in tuple(result):
        a, b, kind = span
        value = text[a:b]
        if kind in NAME_TYPES and (
            any(x <= a and b <= y for x, y in neg)
            or bool(re.search(r"\d", value))
            or value.casefold() in INVALID_NAME
        ):
            result.discard(span)
        elif kind == BIRTH and not _valid_date(value) and re.fullmatch(r"[\d./ -]{14,}", value):
            result.discard(span)
    proposals = []
    for kind, rules in RULES.items():
        for side, rule in enumerate(rules):
            for m in rule.finditer(text):
                a, b = m.span("value")
                value = text[a:b]
                if not _valid_match(text, m, side):
                    continue
                if kind == BIRTH:
                    if not _valid_date(value):
                        continue
                    style = (
                        "date_text"
                        if re.search(r"[a-zа-яё]", value, re.I)
                        else "date_iso"
                        if re.match(r"\d{4}", value)
                        else "date_numeric"
                    )
                else:
                    if not _valid_name(value) or (a, b) in neg:
                        continue
                    style = {"ИМЯ": "given_name", "ФАМИЛИЯ": "surname", "ОТЧЕСТВО": "patronymic"}[
                        kind
                    ]
                proposals.append(
                    ((a, b, kind), style + ("_after" if side == 0 else "_before"), True)
                )
    proposals.extend((span, subtype, False) for span, subtype in _full_names(text))
    for span, subtype, explicit in proposals:
        if span in result:
            continue
        conflicts = {p for p in result if _overlap(span, p)}
        # Explicit field evidence can correct the role or extend a truncated date.
        if conflicts and not (
            explicit
            and all(
                (
                    span[:2] == p[:2]
                    and p[2]
                    in NAME_TYPES
                    | {"ГОРОД", "МЕСТО_РОЖДЕНИЯ", "МЕСТОПОЛОЖЕНИЕ", "УЛИЦА", "ДОЛЖНОСТЬ"}
                    and span[2] in NAME_TYPES
                )
                or (span[2] == p[2] == BIRTH and span[0] <= p[0] and p[1] <= span[1])
                for p in conflicts
            )
        ):
            continue
        result.difference_update(conflicts)
        result.add(span)
        if trace is not None:
            trace[span] = subtype
    return result
