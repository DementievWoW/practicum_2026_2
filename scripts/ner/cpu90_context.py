"""Second CPU experiment: scoped caption links, document headers, numeric fields."""
import re

import cpu90_fields as first


# Avoid extending a multiword institution to the next sentence.
ISSUER = re.compile(
    r"(?:(?:[^\W\d_][\w-]*|г\.|ул\.|р-н|отд\.|№)[ \t]+){1,14}[\w-]+" + first.END, re.I)
DOC = re.compile(
    r"\b(?:(?P<passport>паспорт(?:а|е)?(?: рф)?|passport)(?! (?:тс|транспортного))"
    r"|водительск\w+ (?:удостоверени\w+|прав\w*)|ву|driver'?s? licen[cs]e|driving licen[cs]e)"
    r"[\s:,-]{1,6}(?:сери[яю]|series)[\s:=№-]{1,5}"
    r"(?P<series>\d{2} *[a-zа-яё\d]{2})[\s,;]{1,5}(?:и |and )?"
    r"(?:номер|number|№)[\s:=№-]{1,5}(?P<number>\d{6})(?!\w)", re.I)
ISSUED = re.compile(r"[,;\s]{1,5}(?:кем выдан|выдан|issued by)[\s:=-]{1,5}", re.I)
CAPTIONS = {
    **first.CAPTIONS,
    "ФАМИЛИЯ": r"фамили[яю](?: [а-яё-]{3,24}а)?|last name|surname|family name",
    "КАРТА_PIN": r"(?:карточный |card )?pin(?: карты)?|пин(?:-код)? карты",
    "КАРТА_СРОК": first.CAPTIONS["КАРТА_СРОК"] + r"|действует до|со сроком",
    "СЧЕТ": r"(?:личный )?банковский сч[её]т|сч[её]т (?:владельца|физлица)|personal bank account",
    "КОРР_СЧЕТ": r"корреспондентский сч[её]т|корсч[её]т|к/с|correspondent account",
    "РАСЧЕТНЫЙ_СЧЕТ": r"расч[её]тный(?: сч[её]т)?|р/с|settlement account",
    "ЭСП": first.CAPTIONS["ЭСП"] + r"|номер электронного средства платежа",
    "VIN": r"vin(?:-код)?",
    "IBAN": r"iban|ибан",
    "ИНН_ЮЛ": r"инн(?: юрлица| юридического лица| организации)?",
    "ИНН_ФЛ": r"(?:личный )?инн(?: физлица| физического лица)?",
    "ОГРН": r"огрн",
    "СНИЛС": r"снилс",
    "БИК": r"бик",
    "ЛОГИН": r"логин|login|username",
    "ПАРОЛЬ": r"пароль|password",
    "ТОКЕН": first.CAPTIONS["ТОКЕН"] + r"|токен(?: приложения)?|token",
}
ACCOUNT = r"(?:[0-9OО][ \t]*){19}\d"
SHAPES = {
    **first.SHAPES,
    "ГЕОЛОКАЦИЯ": first.COORD.replace("[NS]", "[NSМСЮ]").replace("[EW]", "[EWЕВЗ]"),
    "СЧЕТ": ACCOUNT, "КОРР_СЧЕТ": ACCOUNT, "РАСЧЕТНЫЙ_СЧЕТ": ACCOUNT,
    "КАРТА_PIN": r"\d{4}",
    "VIN": r"[A-ZА-Я0-9]{17}",
    "IBAN": r"[a-z]{2}\d{2}(?:[ ]?[a-z\d]{4}){2,7}(?:[ ]?[a-z\d]{1,3})?",
    "ИНН_ЮЛ": r"\d{10}", "ИНН_ФЛ": r"\d{12}", "ОГРН": r"\d{13}", "БИК": r"\d{9}",
    "СНИЛС": r"\d{3}[- ]?\d{3}[- ]?\d{3}[ -]?\d{2}",
    "ЛОГИН": r"[\w.-]{2,64}", "ПАРОЛЬ": r"""[^\s"'«»]{5,128}""",
    "ГОСНОМЕР": r"[а-яa-z] *[0-9оo]{3} *[а-яa-z]{2} *\d{2,3}",
}
CLOSED = {kind: re.compile("(?:" + expr + ")", re.I) for kind, expr in SHAPES.items()}
KEYS = tuple(CAPTIONS)
CUE = re.compile(r"(?<![\w-])(?:" + "|".join(f"(?P<c{i}>{expr})" for i, expr in
                 enumerate(CAPTIONS.values())) + r")(?![\w-])", re.I)
QUOTED = re.compile(r"""(?P<open>["«“'\[])(?P<body>[^"»”'\]\r\n]{1,128})(?P<close>["»”'\]])""")
BRIDGE = re.compile(
    r"""["»']?\s{0,3}(?:(?:внесли|ввели|указали|приняли|сохранили|подписан[ао]?|"""
    r"""указан[ао]?|записан[ао]?|равен|is|was|equals|as|как)\s{1,3}){0,2}"""
    r"""(?:[:=→⇒—–>\-]\s{0,3})?""", re.I)
AFTER = re.compile(r"\s{1,3}(?:under|as|in the field|в поле|в графе)\s{1,3}[«\"]?", re.I)
FIXED = {"ВУ_СЕРИЯ", "ВУ_НОМЕР", "ПАСПОРТ_СЕРИЯ", "ПАСПОРТ_НОМЕР",
         "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "ГЕОЛОКАЦИЯ", "ГОСНОМЕР", "ОСАГО", "ПТС", "VIN",
         "СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ", "КОРР_СЧЕТ", "ЭСП", "КАРТА_СРОК", "КАРТА_CVV",
         "ОГРН", "СНИЛС", "ИНН_ЮЛ", "ИНН_ФЛ", "БИК", "SWIFT"}
CARD = re.compile(r"\b(?:карт(?:а|ы|е|у|ой|очки|очный)|card|pan|cvv2?|cvc2?)\b", re.I)
BANK_NAME = re.compile(r"""\bбанк\s+(?:«[^«»\r\n]{2,70}»|"[^"\r\n]{2,70}")""", re.I)
STOP = re.compile(r"(?=$|[\s,;:|!?\]»”]|[.](?!\w))")


def validated(kind, value):
    if not value or len(value) < 2 or first.BLANK.fullmatch(value):
        return False
    if kind == "ПАСПОРТ_КЕМ_ВЫДАН":
        return bool(ISSUER.fullmatch(value))
    hit = CLOSED[kind].fullmatch(value)
    if not hit:
        return False
    if kind == "ГЕОЛОКАЦИЯ":
        return (abs(float(hit["lat"].replace(",", "."))) <= 90 and
                abs(float(hit["lon"].replace(",", "."))) <= 180)
    if kind in {"ПАРОЛЬ", "ТОКЕН", "VIN"}:
        return not value.isalpha()
    return True


def proposals(text):
    for a, b, k in first.proposals(text):
        if k == "ПАСПОРТ_КЕМ_ВЫДАН":
            hit = ISSUER.match(text, a)
            if hit:
                yield a, hit.end(), k
        else:
            yield a, b, k
    for hit in DOC.finditer(text):
        if first.NEGATIVE.search(text[max(0, hit.start() - 24):hit.start()]):
            continue
        prefix = "ПАСПОРТ" if hit["passport"] else "ВУ"
        if prefix == "ПАСПОРТ" and not hit["series"].replace(" ", "").isdigit():
            continue
        yield *hit.span("series"), prefix + "_СЕРИЯ"
        yield *hit.span("number"), prefix + "_НОМЕР"
        after = ISSUED.match(text, hit.end())
        if after and prefix == "ПАСПОРТ":
            issuer = ISSUER.match(text, after.end())
            if issuer:
                yield *issuer.span(), "ПАСПОРТ_КЕМ_ВЫДАН"
    for hit in BANK_NAME.finditer(text):
        yield *hit.span(), "БАНК"

    for cue in CUE.finditer(text):
        k = KEYS[cue.lastindex - 1]
        before = text[max(0, cue.start() - 96):cue.start()]
        if first.NEGATIVE.search(before):
            continue
        if k == "КАРТА_PIN" and not CARD.search(before + cue[0]):
            continue
        if k == "КАРТА_СРОК" and not CARD.search(before + cue[0]) and "expir" not in cue[0].lower():
            continue
        link = BRIDGE.match(text, cue.end())
        pos = link.end()
        quote = QUOTED.match(text, pos)
        if quote and first.WRAP[quote["open"]] == quote["close"]:
            if validated(k, quote["body"]):
                yield *quote.span("body"), k
            continue
        if k in FIXED and pos > cue.end():
            kinds = [k]
            if k == "ИНН_ЮЛ" and cue[0].lower() == "инн":
                kinds.append("ИНН_ФЛ")
            for kind in kinds:
                hit = CLOSED[kind].match(text, pos)
                if hit and STOP.match(text, hit.end()) and validated(kind, hit[0]):
                    yield *hit.span(), kind
        elif k in {"ИМЯ", "ФАМИЛИЯ", "ОТЧЕСТВО", "ДОЛЖНОСТЬ", "ОТРАСЛЬ"} and link[0].strip() in {"-", ">", "—", "→"}:
            hit = first.VALUES[k].match(text, pos)
            if hit and validated(k, hit[0]):
                yield *hit.span(), k

    for quote in QUOTED.finditer(text):
        if first.WRAP[quote["open"]] != quote["close"]:
            continue
        after = AFTER.match(text, quote.end())
        cue = CUE.match(text, after.end()) if after else None
        if cue:
            k = KEYS[cue.lastindex - 1]
            if validated(k, quote["body"]):
                yield *quote.span("body"), k


SECOND_NAME = re.compile(
    r"\b(?:второ[её]|среднее|дополнительное|middle|second)(?:[ _-]+(?:личное|given))?"
    r"[ _-]+(?:имя|name)[\s»”'\"=:—→\[\-]{0,8}(?:\w{1,12}[\s«\"'\[]{1,4})?$", re.I)
NOT_A_BANK = re.compile(r"\b(?:шрифт\w*|font|книг\w*|фильм\w*|роман\w*|игр[аы]|movie|novel)\b", re.I)
PLACEHOLDER = re.compile(r"(?:тест|образец|пример|нет данных|не задан\w*|не применимо|логин|пароль|username|password)", re.I)


def allowed(text, a, b, kind):
    head = text[max(0, a - 96):a]
    if kind == "ИМЯ" and SECOND_NAME.search(head):
        return False
    if kind == "БАНК" and NOT_A_BANK.search(re.split(r"[.;!?\r\n]", head)[-1]):
        return False
    return not PLACEHOLDER.fullmatch(text[a:b])


def extend(text, base, *, guarded=True):
    result = set(base)
    spans = sorted(set(proposals(text)), key=lambda s: (s[0], -s[1], s[2]))
    for a, b, kind in spans:
        if guarded and not allowed(text, a, b, kind):
            continue
        conflicts = {(i, j, k) for i, j, k in result if i < b and j > a}
        if all(a <= i < j <= b and (k in first.REPLACE.get(kind, ()) or
               (k == kind and kind in {"БАНК", "ПАСПОРТ_КЕМ_ВЫДАН", "ТОКЕН", "COOKIE"}))
               for i, j, k in conflicts):
            result.difference_update(conflicts)
            result.add((a, b, kind))
    return result


def variants(text, baseline):
    return {"v6": baseline, "context": extend(text, baseline, guarded=False),
            "guarded": extend(text, baseline)}
