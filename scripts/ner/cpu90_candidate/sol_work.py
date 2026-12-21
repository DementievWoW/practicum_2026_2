"""Conservative field-oriented recognition of organization and employment data."""

import re

LABELS = {
    "ОТРАСЛЬ": r"отрасл(?:ь|евая принадлежность)(?: организации| предприятия| компании)?|сфера (?:экономической )?деятельности(?: организации| компании)?|область экономической деятельности|(?:economic |business )?industry(?: sector)?|sector of operation|business sector|field of (?:business|economic activity)",
    "ДОЛЖНОСТЬ": r"(?:занимаемая |служебная |наименование )?должность(?: работника| сотрудника| представителя)?|job (?:title|position)|(?:employee(?:\'s)? |occupational |official )position|position|employee title",
    "ЗАРПЛАТА": r"(?:согласованная |месячная )?заработная плата|размер заработной платы|зарплата(?: сотрудника)?|оклад|оплата труда работника|(?:agreed |monthly |employee(?:\'s)? )?(?:salary|wage|pay)(?: amount)?|gross salary|base salary",
    "ОРГАНИЗАЦИЯ": r"(?:полное |сокращ[её]нное |фирменное )?наименование(?: организации| юридического лица| компании| поставщика| предприятия)|фирменное наименование|название (?:организации| юридического лица|компании|предприятия)|(?:company|organization|organisation|legal entity|supplier(?:\'s)?|employer(?:\'s)?) (?:business |legal |registered )?name|registered business name",
}

# A separator is required: field words occurring in prose alone are insufficient.
PREFIX = r'(?:[»”"]?[ \t]*(?:\(заполненное поле\))?[ \t]*[:=—–-][ \t]*|[»”"][ \t]+(?:сверена запись|подтверждено|внесено|записано|значение|запись)[ \t]+|[ \t]+(?:is|was)[ \t]+|[ \t]*,[ \t]*(?:enter|record)[ \t]+)'
REVERSE = r'(?:\([ \t]*{label}[ \t]*\)|(?:for|under)[ \t]+{label}(?=[.;\n,]|$)|(?:в позиции|в строке|в графе)[ \t]+[«"]{label}[»"](?![ \t]+(?:внесено|записано|сверена|подтверждено|значение|запись)))'
FORWARD = {
    k: re.compile(r"(?<![\w-])(?:" + v + r")(?![\w-])" + PREFIX, re.I) for k, v in LABELS.items()
}
BACKWARD = {k: re.compile(REVERSE.format(label="(?:" + v + ")"), re.I) for k, v in LABELS.items()}
MONEY = re.compile(
    r"(?:[$€£₽]\s*)?\d+(?:(?:[ \u00a0\u202f,.])\d{2,3})*(?:\s*(?:₽|руб(?:\.|лей|ля)?|RUB|USD|EUR|GBP|доллар(?:ов|а)?|евро|[€$£]))?\s*(?:в месяц|ежемесячно|в год|ежегодно|в неделю|/\s*(?:мес\.?|месяц|год|нед\.?|час|month|year|week|hour)|per (?:month|year|week|hour)|monthly|annually|weekly|a (?:month|year|week))?",
    re.I,
)
CURRENCY = re.compile(r"₽|руб|RUB|USD|EUR|GBP|доллар|евро|[$€£]", re.I)
PERIOD = re.compile(
    r"ежемесячно|ежегодно|в (?:месяц|год|неделю)|/\s*(?:мес|год|нед|час|month|week|year|hour)|per |monthly|annually|weekly|a (?:month|year|week)",
    re.I,
)
LEGAL = re.compile(
    r'(?<!\w)(?:ООО|ПАО|ОАО|ЗАО|АО|НКО|ГУП|МУП|ФГУП|АНО|ЧОУ|ИП)\s+(?:«[^«»\n]{2,100}»|"[^"\n]{2,100}")|\b[\w&][\w& .\-]{1,60}\s+(?:LLC|Ltd\.?|Inc\.?|GmbH|PLC|Corp\.?)\b',
    re.I,
)
BAD = re.compile(
    r"\b(?:budget|invoice|order amount|project cost|service fee|total|бюджет|итого|стоимость|сумма заказа|услуг[аи]|сч[её]т на оплату|техническая роль|роль доступа|access role|system role|server role|user role|permission|admin rights)\b",
    re.I,
)
TRIM_PREFIX = re.compile(
    r'^(?:(?:указываю|указано|зафиксировать|указать|представлена запись|подтверждена запись|сведения|значение|recorded as|the record shows|entry is|value is|enter|record|listed as)\s+|[«"“])+',
    re.I,
)
STOP = re.compile(
    r';|\n|\r|\s+(?:recorded as|verified entry|the entry for|the record shows|расхождений нет|указываю|сообщаю сведения|подтверждаю запись|установлено, что)\b|[»”"](?=\s*[.;,)]|$)|\.(?=\s|$)',
    re.I,
)


def _trim(text, a, b, label):
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    cut = TRIM_PREFIX.match(text[a:b])
    if cut:
        a += cut.end()
    while b > a and text[b - 1] in ' \t«»"“”.,;:—–()':
        if label == "ОРГАНИЗАЦИЯ" and text[b - 1] in '»"' and re.search(r'[«"]', text[a : b - 1]):
            break
        if label == "ЗАРПЛАТА" and text[b - 1] == "." and re.search(r"/\s*мес\.$", text[a:b], re.I):
            break
        b -= 1
    return a, b


def _valid(value, label):
    if not value or len(value) > 120 or BAD.search(value):
        return False
    if label == "ЗАРПЛАТА":
        m = MONEY.fullmatch(value)
        return bool(m and CURRENCY.search(value))
    if label == "ОРГАНИЗАЦИЯ":
        return bool(
            re.search(r"[A-Za-zА-Яа-яЁё]", value)
            and not re.search(r"\b(?:банк|bank|банковский)\b", value, re.I)
            and len(value.split()) <= 12
            and not re.search(r"[:=;]", value)
        )
    if not re.fullmatch(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\- /&,]*(?:[A-Za-zА-Яа-яЁё])", value):
        return False
    if len(value.split()) > 9 or re.search(
        r"\b(?:номер|данные|значение|запись|поле|подпись|сфера|отрасль|position|field|entry|data|value|number|record|name|должность)\b",
        value,
        re.I,
    ):
        return False
    if label == "ДОЛЖНОСТЬ" and re.fullmatch(
        r"(?:admin(?:istrator)?|root|user|guest|member|viewer|editor|owner|пользователь|гость|администратор|оператор)",
        value,
        re.I,
    ):
        return False
    return True


def _forward_span(text, a, label):
    if label == "ЗАРПЛАТА":
        while a < len(text) and text[a] in ' «"“':
            a += 1
        m = MONEY.match(text, a)
        if m:
            return _trim(text, a, m.end(), label)
    if label == "ОРГАНИЗАЦИЯ":
        offset = a + 1 if text[a : a + 1] in '«"“' else a
        m = LEGAL.match(text, offset)
        if m:
            return m.span()
    stop = STOP.search(text, a, min(len(text), a + 121))
    b = stop.start() if stop else min(len(text), a + 121)
    # A quoted value ends at its own closing quote, even when the next words are prose.
    if text[a : a + 1] in '«"“':
        close = {"«": "»", '"': '"', "“": "”"}[text[a]]
        i = text.find(close, a + 1, b + 1)
        if i >= 0:
            b = i
    return _trim(text, a, b, label)


def _backward_span(text, end, label):
    start = max(0, end - 140)
    raw = text[start:end]
    if label == "ЗАРПЛАТА":
        opts = [m for m in MONEY.finditer(raw) if not raw[m.end() :].strip(' \t»”"')]
        if opts:
            return _trim(text, start + opts[-1].start(), start + opts[-1].end(), label)
    if label == "ОРГАНИЗАЦИЯ":
        opts = [m for m in LEGAL.finditer(raw) if not raw[m.end() :].strip(' \t»”"]')]
        if opts:
            return start + opts[-1].start(), start + opts[-1].end()
    # Closing wrapper quote belongs to the field, not the value.
    raw = raw.rstrip(' \t»”"')
    markers = list(
        re.finditer(
            r'[;\n\r:«"“]|\.(?=\s)|(?:\b(?:указываю|зафиксировать|указать|представлена запись|подтверждена запись|recorded as|the record shows|enter|recorded value)\s+)',
            raw,
            re.I,
        )
    )
    if markers:
        start += markers[-1].end()
    return _trim(text, start, end, label)


def extend(text, predictions, trace=None):
    out = set(predictions)
    candidates = []
    for label, pat in FORWARD.items():
        for m in pat.finditer(text):
            a, b = _forward_span(text, m.end(), label)
            if _valid(text[a:b], label):
                candidates.append((a, b, label, "field_forward"))
    for label, pat in BACKWARD.items():
        for m in pat.finditer(text):
            a, b = _backward_span(text, m.start(), label)
            if _valid(text[a:b], label):
                candidates.append((a, b, label, "field_reverse"))
    for a, b, label, direction in sorted(set(candidates), key=lambda x: (x[0], -x[1], x[2], x[3])):
        span = (a, b, label)
        if span in out:
            continue
        conflicts = {p for p in out if p[0] < b and a < p[1]}
        # Only repair same-class boundaries with a strong field cue and overlapping content.
        if conflicts and not all(
            (p[2] == label and min(p[1], b) - max(p[0], a) >= 0.5 * max(p[1] - p[0], b - a))
            for p in conflicts
        ):
            continue
        out.difference_update(conflicts)
        out.add(span)
        if trace is not None:
            prefix = {
                "ОТРАСЛЬ": "industry",
                "ДОЛЖНОСТЬ": "job_title",
                "ЗАРПЛАТА": "salary_periodic" if PERIOD.search(text[a:b]) else "salary_amount",
                "ОРГАНИЗАЦИЯ": "organization_legal_form"
                if LEGAL.fullmatch(text[a:b])
                else "organization_named",
            }[label]
            trace[span] = prefix + "_" + direction
    return out
