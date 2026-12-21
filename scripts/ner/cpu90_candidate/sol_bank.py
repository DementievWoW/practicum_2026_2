"""Contextual bank identifiers and legal-form bank names."""

import re

from pii_checks import IBAN_LENGTHS, iban_valid, swift_valid

FLAGS = re.I
CAPTIONS = {
    "ЭСП": r"\b(?:номер\s+|идентификатор\s+)?(?:эсп|электронн\w*\s+(?:плат[её]жн\w*\s+средств\w*|средств\w*\s+платеж\w*|кошел[её]к\w*|кошель\w*)|плат[её]жн\w*\s+электронн\w*\s+средств\w*|e[- ]?wallet|electronic\s+(?:wallet|payment\s+(?:instrument|means)))(?:\s+(?:number|identifier|id))?\b",
    "SWIFT": r"\b(?:(?:код\s+(?:банка\s+в\s+сети\s+)?)?swift(?:[/_-]bic|[-_ ]code)?|bic[/_-]swift|свифт|международн\w*\s+(?:банковск\w*\s+код|код\s+банка)|international\s+bank\s+(?:identifier|code)|bank\s+identifier\s+code)\b",
    "IBAN": r"\b(?:iban|ибан|международн\w*\s+(?:банковск\w*\s+номер|номер\s+банковск\w*\s+сч[её]та)|international\s+bank\s+account\s+number)\b",
    "БИК": r"\b(?:бик(?:\s+банка)?|банковск\w*\s+идентификационн\w*\s+код|russian\s+bank\s+identification\s+code|bic)\b",
    "КОРР_СЧЕТ": r"\b(?:корр?(?:еспондентск\w*)?\.?\s*(?:сч[её]т\w*|расч[её]т\w*)|корсч[её]т\w*|к\s*/\s*с|correspondent[ _]+(?:settlement[ _]+)?account|сч[её]т\w*\s+для\s+корреспондентск\w*\s+расч[её]т\w*)\b",
    "РАСЧЕТНЫЙ_СЧЕТ": r"\b(?:расч[её]тн\w*\s+сч[её]т\w*|р\s*/\s*с|р\.с\.|сч[её]т\w*\s+(?:организаци\w*|фирм\w*|юрлиц\w*)|(?:business|corporate|company\w*|settlement|current)[ _]+(?:current[ _]+|settlement[ _]+)?account|settlement_account)\b",
    "СЧЕТ": r"\b(?:personal\s+account|private\s+account|bank\s+account|account\s+number|личн\w*\s+(?:банковск\w*\s+)?сч[её]т\w*|банковск\w*\s+сч[её]т\w*)\b",
    "БАНК": r"\b(?:наименование\s+банка|название\s+банка|(?:наименование|название)\s+кредитн\w*\s+организаци\w*|обслуживающ\w*\s+банк|банк\s+получателя|bank\s+name|name\s+of\s+(?:the\s+)?bank|beneficiary\s+bank(?!\s+(?:identifier|code|account)))\b",
    "OTHER": r"\b(?:заказ\w*|накладн\w*|заявк\w*|артикул\w*|квитанци\w*|штрихкод\w*|трек\w*|инн|tax\s+id|order|invoice|receipt|barcode|item\s+code|tracking|номер\s+карт\w*|card\s+number|кпп|огрн|reference\s+(?:number|code))(?:\s+(?:number|code|id|ref))?\b",
}
LABELS = {label: re.compile(pattern, FLAGS) for label, pattern in CAPTIONS.items()}
BREAK = re.compile(r"[;|!?\n]|\.(?=\s+[А-ЯA-Z]|$)")
LEFT_BRIDGE = re.compile(
    r"^[\s\"'«»“”‘’()\[\]<>:№#=—–,\-]*(?:(?:внесен\w*|вписан\w*|ввел\w*|введен\w*|записан\w*|указан\w*|значени\w*|заполненн\w*|поле|строк\w*|запись|граф\w*|банка|организаци\w*|юридическ\w*|лица|для|расч[её]т\w*|is|was|value|entered|recorded|number|code|entry|field|as|here|enter|identified|in|format|of|the)\b[\s\"'«»“”‘’()\[\]<>:№#=—–,\-]*){0,7}$",
    FLAGS,
)
RIGHT_BRIDGE = re.compile(
    r"^[\s\"'«»“”‘’()\[\]<>:№#=—–,\-]*(?:(?:в\s+(?:качестве|позиции|поле|строке|графе)|указан\w*|записан\w*|как|это|является|для|номер|идентификатор|в|под|under|for|as|is|was|entered|recorded|listed|in|into|the|field|labelled|labeled)\b[\s\"'«»“”‘’()\[\]<>:№#=—–,\-]*){0,7}$",
    FLAGS,
)
ESP = re.compile(r"(?<![\w-])\d{3}[-–]\d{10}(?![\w-])")
SWIFT = re.compile(r"(?<![\w-])[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?(?![\w-])")
ACCOUNT = re.compile(r"(?<![\w-])(?:\d[ .\u00a0]?){19}\d(?![\w-])")
BIK = re.compile(r"(?<![\w-])04\d{7}(?![\w-])")
BANK = re.compile(
    r"(?<!\w)(?:(?:ПАО|АО|ОАО|ЗАО|АКБ|КБ|ООО)\s+(?:Банк\s+)?|(?:Банк|Bank)\s+)[«“\"][^«»“”\"\n]{2,70}[»”\"]"
)
IBAN_START = re.compile(r"(?<![\w-])[A-Z]{2}\d{2}", FLAGS)


def owner(text, a, b):
    left = BREAK.split(text[max(0, a - 100) : a])[-1]
    right = BREAK.split(text[b : b + 100])[0]
    answers = []
    for tag, pattern in LABELS.items():
        for hit in pattern.finditer(left):
            bridge = left[hit.end() :]
            if LEFT_BRIDGE.fullmatch(bridge):
                answers.append((len(bridge), -len(hit[0]), 0, tag))
        for hit in pattern.finditer(right):
            bridge = right[: hit.start()]
            if RIGHT_BRIDGE.fullmatch(bridge):
                answers.append((len(bridge), -len(hit[0]), 1, tag))
    if not answers:
        return None
    return min(answers)[-1]


def ibans(text):
    for hit in IBAN_START.finditer(text):
        country = hit[0][:2].upper()
        size = IBAN_LENGTHS.get(country)
        if size is None:
            continue
        pos = hit.end()
        total = 4
        while total < size and pos < len(text):
            if total % 4 == 0 and text[pos] in " \u00a0\u202f":
                pos += 1
            if pos == len(text) or not re.fullmatch(r"[A-Za-z0-9]", text[pos]):
                break
            total += 1
            pos += 1
        if (
            total == size
            and (pos == len(text) or not text[pos].isalnum())
            and iban_valid(text[hit.start() : pos])
        ):
            yield hit.start(), pos


def extend(text, predictions, trace=None):
    out = set(predictions)

    def publish(a, b, label, subtype, allowed=frozenset()):
        span = a, b, label
        if span in out:
            return
        overlaps = {s for s in out if s[0] < b and s[1] > a}
        if any(s[0] < a or s[1] > b or s[2] not in allowed for s in overlaps):
            return
        out.difference_update(overlaps)
        out.add(span)
        if trace is not None:
            trace[span] = subtype

    for hit in ESP.finditer(text):
        a, b = hit.span()
        if owner(text, a, b) == "ЭСП":
            publish(a, b, "ЭСП", "wallet_number", {"ИНН_ЮЛ", "КАРТА_PAN", "ИНН_ФЛ"})
    for a, b in ibans(text):
        if owner(text, a, b) == "IBAN":
            publish(
                a,
                b,
                "IBAN",
                "iban_grouped" if re.search(r"\s", text[a:b]) else "iban_compact",
                {"СЧЕТ", "КОРР_СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ", "IBAN"},
            )
    for hit in SWIFT.finditer(text):
        a, b = hit.span()
        if not swift_valid(hit[0]) or owner(text, a, b) != "SWIFT":
            continue
        if not any(c.isdigit() for c in hit[0]) and (
            re.match(r"\s+[A-Z]{2,}\b", text[b:])
            or re.match(
                r"\s+(?:was|is|must|will)\s+(?:sent|required|specified|provided)\b", text[b:], FLAGS
            )
        ):
            continue
        publish(a, b, "SWIFT", "swift_branch" if b - a == 11 else "swift_institution")
    for hit in ACCOUNT.finditer(text):
        a, b = hit.span()
        prefix = re.sub(r"\D", "", hit[0])[:5]
        label = (
            "КОРР_СЧЕТ"
            if prefix in {"30101", "30102"}
            else "РАСЧЕТНЫЙ_СЧЕТ"
            if prefix
            in {
                "40501",
                "40502",
                "40503",
                "40601",
                "40602",
                "40603",
                "40701",
                "40702",
                "40703",
                "40802",
            }
            else None
        )
        if label and owner(text, a, b) == label:
            publish(
                a,
                b,
                label,
                "correspondent_account" if label == "КОРР_СЧЕТ" else "settlement_account",
                {"СЧЕТ", "КОРР_СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ"},
            )
    for hit in BIK.finditer(text):
        a, b = hit.span()
        if owner(text, a, b) == "БИК":
            publish(a, b, "БИК", "domestic_bank_identifier")
    for hit in BANK.finditer(text):
        a, b = hit.span()
        if owner(text, a, b) == "БАНК":
            publish(a, b, "БАНК", "legal_form_bank_name", {"ОРГАНИЗАЦИЯ"})
    return out
