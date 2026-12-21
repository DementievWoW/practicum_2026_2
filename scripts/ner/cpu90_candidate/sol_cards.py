"""Payment-card fields with local semantic and shape checks."""

import re

PAN = "КАРТА_PAN"
PIN = "КАРТА_PIN"
CVV = "КАРТА_CVV"
EXP = "КАРТА_СРОК"

_CARD = r"(?:\bкарт(?:а|ы|е|у|ой|очки|очка|очке|очку|очкой)\b|\bкредитк\w*|\bпластик\w*|\b(?:payment |bank |credit |debit )?card(?:holder)?(?:'s)?\b)"
_NOT_CARD = r"(?:сетев\w* карт|карт\w* товар|карт\w* книг|карт\w* местност|network card|library card|membership card|museum card|graphics card)"
_CARD_RE = re.compile(_CARD, re.I)
_NOT_CARD_RE = re.compile(_NOT_CARD, re.I)
_NEG = re.compile(
    r"\b(?:одноразов\w*|sms|смс|otp|transaction (?:authori[sz]ation|verification)|код авторизац\w*|код подтверждени\w*|парол\w*|штрих.?код\w*|артикул\w*|номер (?:заказ|чек|квитанц|парти|накладн|заявк)\w*|tracking|barcode|receipt|order number|invoice|batch number|эсп|wallet|кошел\w*|диагност\w*|зам\w*|телевизор\w*|детск\w* блокиров\w*|maintenance|device PIN|sim(?:[- ]card)?|door|elevator|sales period|passport|паспорт\w*|driver.?s licen[cs]e|страхов\w* полис|отч[её]тн\w* период)\b",
    re.I,
)

_CUES = [
    (
        PIN,
        "pin_explicit",
        r"\b(?:pin[- _]?(?:code|код)?|пин[- ]?(?:код)?)\b(?:\s+(?:держател\w*|банковск\w*|плат[её]жн\w*)?\s*"
        + _CARD
        + r")?",
        "pin",
    ),
    (
        PIN,
        "pin_personal",
        r"\b(?:персональн\w* идентификационн\w* номер|personal identification number)\b",
        "pin",
    ),
    (PIN, "pin_cashpoint_suffix", r"\bдля (?:ATM|банкомат\w*)\b", "card"),
    (
        PIN,
        "pin_cashpoint",
        r"(?:\b(?:личн\w*\s+)?код(?:ом|а|у)?\b[^\d;,.!?\n]{0,40}\b(?:банкомат\w*|сняти\w* наличн\w*|ATM|терминал\w*)\b|\b(?:ATM|cashpoint|cash machine)\s+(?:PIN|code)\b|\bчетыре цифры\b[^\d;,.!?\n]{0,65}\bдоступ\w* к карт\w*|\bкод банковск\w* карт\w*)",
        "card",
    ),
    (CVV, "cvv_acronym", r"(?<!\w)(?:[cс][vв][vвcс]2?|cvn|cid)(?!\w)", "strong"),
    (
        CVV,
        "cvv_security",
        r"(?:\b(?:защитн\w* код|код (?:безопасности|подлинности|проверки))\b(?:\s+(?:банковск\w*|плат[её]жн\w*)?\s*карт\w*)?|\b(?:card\s+)?(?:security code|verification (?:value|digits|code|number))\b)",
        "card",
    ),
    (
        CVV,
        "cvv_signature",
        r"(?:\b(?:три|тр[её]х) цифр\w*\b[^\d;.!?\n]{0,75}\b(?:сзади|оборот\w*|задн\w*|подпис\w*|подпись\w*)\b|\b(?:обратн\w* сторон\w*|оборот\w*)\s+(?:пластиков\w*|банковск\w*)?\s*карт\w*|\b(?:three[- ]digit[s]?|three (?:tiny )?(?:security )?digits|security box|number)\b[^\d;,.!?\n]{0,85}\b(?:signature panel|back of|reverse of|behind the card|its reverse)\b)",
        "card",
    ),
    (
        CVV,
        "cvv_signature_field",
        r"\b(?:signature panel|полос\w* для подпис\w*|обратн\w* сторон\w*)\b[^\d;.!?\n]{0,40}\b(?:code|код|три цифры)\b",
        "card",
    ),
    (CVV, "cvv_signature_adjacent", r"\b(?:signature panel|behind the card|its reverse)\b", "card"),
    (
        EXP,
        "expiry_label",
        r"(?:\b(?:срок|дата (?:истечения срока|окончания действия)|месяц и год окончания(?: действия)?)\b(?:\s+(?:действия\s+)?"
        + _CARD
        + r")?|\b(?:expir(?:y|ation|es)|valid[ ._-]*through|good until|expires on)\b|\b(?:действительн\w* до|год[енна]+ до)\b|\b(?:до какого месяца годна|последн\w* месяц действия)\b)",
        "card",
    ),
    (
        EXP,
        "expiry_month_year",
        r"(?:\b(?:month/year|month and year|месяц и год)\b[^\d;,.!?\n]{0,45}\b(?:card|карт\w*|expiry|expiration|окончани\w*)\b|\bcard\s+(?:expir(?:y|ation)|valid[ ._-]*through)(?: month and year)?\b)",
        "card",
    ),
    (
        PAN,
        "pan_number",
        r"(?:\b(?:полный\s+)?номер\s+(?:(?:банковск\w*|плат[её]жн\w*)\s+)?карт\w*(?:\s+держател\w*)?|\b(?:full\s+)?(?:payment\s+|bank\s+|credit\s+|debit\s+)?card(?:holder(?:'s)?)?\s+(?:account\s+)?number\b)",
        "strong",
    ),
    (PAN, "pan_acronym", r"\bPAN\b(?:\s+карт\w*)?", "strong"),
    (
        PAN,
        "pan_card_description",
        r"\b(?:payment card reads|(?:е[её]|its) номер|номер самой карты)\b|\bдля (?:[а-яё]+\s+)?карты\b",
        "checked",
    ),
    (
        PAN,
        "pan_card_front",
        r"(?:\b(?:card front|лицев\w* сторон\w* карт\w*)\b|\bна (?:банковск\w*|плат[её]жн\w*) карт\w*\b)",
        "strong",
    ),
]
_CUES = [(label, subtype, re.compile(pat, re.I), policy) for label, subtype, pat, policy in _CUES]
# Only horizontal whitespace joins printed digits, including no-break and narrow spaces.
_PAN = re.compile(
    r"(?<![\w\d-])(?:\d{13,19}|\d{4}(?:[ \u00a0\u202f-]\d{4}){2,3}[ \u00a0\u202f-]\d{1,4})(?![\w\d-])"
)
_EXP = re.compile(r"(?<![\w\d/.])(?:0[1-9]|1[0-2])[/.](?:20\d{2}|\d{2})(?![\w\d/.]\d|\d|/)")
_SHORT = re.compile(r"(?<![\w\d./-])\d{3,6}(?![\w\d/-]|\.\d)")


def _luhn(value):
    numbers = [int(x) for x in value if x.isdecimal()]
    return (
        bool(numbers)
        and sum(
            (2 * d - 9 if d > 4 else 2 * d) if i % 2 else d for i, d in enumerate(reversed(numbers))
        )
        % 10
        == 0
    )


def _nearby_card(text, i, j):
    nearby = text[max(0, i - 115) : min(len(text), j + 115)]
    return bool(
        _CARD_RE.search(_NOT_CARD_RE.sub("", nearby))
        or re.search(r"\bpayment form\b", nearby, re.I)
    )


def _distance(gap):
    if re.search(r"[;|\n\d]|[.!](?:\s|$)", gap) and not re.fullmatch(
        r"[;.!?\n]\s*(?:(?:the sample|the customer|I|у меня|я|ответ)\s*(?:reply\s+)?(?:says|entered|is|введено|указано|сказал[а]?)?\s*){1,3}[:—-]?\s*",
        gap,
        re.I,
    ):
        return None
    if len(gap) > 90 or len(re.findall(r"\w+", gap)) > 12:
        return None
    if _NEG.search(gap):
        return None
    # A question followed immediately by the interlocutor's numeric response.
    if "?" in gap and not re.search(r"\?\s*(?:[-—\w]+\s*:)?\s*[«\"'\s—-]*$", gap):
        return None
    return len(gap)


def _candidate(text, i, j, labels, cues):
    value = text[i:j]
    choices = []
    for label, subtype, a, b, policy in cues:
        if label not in labels:
            continue
        if b <= i:
            gap = text[b:i]
            side = "left"
        elif a >= j:
            gap = text[j:a]
            # In "PIN 1234, CVV2 567" the second caption belongs to its own digits.
            if re.match(r"\s+\d{3,6}\b", text[b : b + 12]):
                continue
            side = "right"
            if re.match(r"[\s»\"']*[:=—]\s*[«\"']?\d", text[b : b + 20]):
                continue
        else:
            continue
        dist = _distance(gap)
        if dist is None:
            continue
        if policy in ("card", "pin") and not _nearby_card(text, i, j):
            # PIN at an ATM or cashpoint intrinsically evokes a payment card.
            local = text[max(0, min(i, a) - 30) : min(len(text), max(j, b) + 30)]
            if not (
                label == PIN
                and re.search(r"\b(?:банкомат\w*|cashpoint|cash machine|ATM)\b", local, re.I)
            ):
                continue
        if policy == "checked" and not _luhn(value):
            continue
        if label == PIN and len(value) not in (4, 5, 6):
            continue
        if label == CVV and len(value) not in (3, 4):
            continue
        if label == PAN and not (13 <= sum(x.isdecimal() for x in value) <= 19):
            continue
        if label == PAN and not _luhn(value) and (policy != "strong" or dist > 22):
            continue
        # Reject explicit competing purpose near the number, including device PINs.
        local = text[max(0, i - 42) : min(len(text), j + 33)]
        local_left = re.split(r"[.;!?|\n]", text[max(0, i - 42) : i])[-1]
        local_right = re.split(r"[.;!?|\n]", text[j : min(len(text), j + 33)])[0]
        if _NEG.search(gap) or (label == PIN and _NEG.search(local_left + " " + local_right)):
            continue
        # Stronger captions win when nearly equally close.
        score = dist + (5 if policy in ("card", "pin", "checked") else 0)
        choices.append((score, label, subtype, side, policy))
    if choices:
        return min(choices)
    return None


def extend(text, predictions, trace=None):
    original = set(predictions)
    output = original.copy()
    cues = [
        (label, subtype, *m.span(), policy)
        for label, subtype, pattern, policy in _CUES
        for m in pattern.finditer(text)
    ]
    candidates = []
    numeric = []
    for m in _PAN.finditer(text):
        numeric.append(m.span())
        candidates.append((*m.span(), {PAN}))
    for m in _EXP.finditer(text):
        numeric.append(m.span())
        candidates.append((*m.span(), {EXP}))
    for m in _SHORT.finditer(text):
        i, j = m.span()
        if not any(a < j and i < b for a, b in numeric):
            candidates.append((i, j, {PIN, CVV}))
    for i, j, labels in candidates:
        selected = _candidate(text, i, j, labels, cues)
        if not selected and labels == {EXP}:
            left = text[max(0, i - 80) : i]
            if re.search(
                r"(?:card front|лицев\w* сторон\w* карт\w*)\s*[:—-]?\s*(?:\d[ \u00a0\u202f-]?){13,19}\s*,\s*$",
                left,
                re.I,
            ):
                selected = (0, EXP, "expiry_printed_front", "left", "strong")
        if not selected:
            continue
        score, label, subtype, side, policy = selected
        span = i, j, label
        if span in output:
            continue
        overlaps = {s for s in output if s[0] < j and i < s[1]}
        # A specific card caption can correct the other short-card-code label.
        if overlaps and not (
            score <= 40
            and all(
                (s[0] == i and s[1] == j and s[2] in {PIN, CVV} and label in {PIN, CVV})
                or (
                    label == PAN
                    and _luhn(text[i:j])
                    and s[2]
                    in {
                        PAN,
                        "СЧЕТ",
                        "КОРР_СЧЕТ",
                        "РАСЧЕТНЫЙ_СЧЕТ",
                        "ДАТА_РОЖДЕНИЯ",
                        "ИНН_ФЛ",
                        "ИНН_ЮЛ",
                        "ТЕЛЕФОН",
                    }
                    and i <= s[0] < s[1] <= j
                )
                for s in overlaps
            )
        ):
            continue
        output.difference_update(overlaps)
        output.add(span)
        if trace is not None:
            trace[span] = subtype + "_" + side
    return output
