"""Recover image boxes for OCR-confused short labels and mixed alphabets."""
import re

import cpu90_evidence as evidence
import cpu90_pairs as pairs
import cpu90_scope as scope
import cpu90_typography as ty


# Never rewrite the OCR string or its geometry. A missing glyph or spurious
# separator still belongs to the original character interval inside the box.
UPPER = r"A-ZА-ЯЁ"
PIN = re.compile(r"\b(?:[PР][I1ИТ][NПМ]|пин(?:-код)?)(?: карты)?[ :=—-]{1,6}(\d{4})\b", re.I)
PAN = re.compile(rf"\b(?:[PР][AА][NПМ]|номер|number)[ :=—-]{{1,6}}({scope.PAN}){ty.END}", re.I)
CVV = re.compile(r"\b[СC][VУ][СCVУ]2?(?: равен| is)?[ :=—-]{1,6}(\d{3,4})\b", re.I)
CARD = re.compile(r"\b(?:карт[аеыу]|card|cvv2?|cvc2?|срок действия)\b", re.I)
OTP = re.compile(r"\b(?:смс|sms|otp|одноразов\w*|подтверждени\w*|verification|one[ -]time)\b", re.I)
PAY = re.compile(rf"(?<![\d.,]){ty.NUM} +[РPрp]\.? +{ty.PERIOD}{ty.END}", re.I)
MAC = re.compile(r"(?<!\w)(?:[A-FАВСЕ0-9]{2} *[:-] *){5}[A-FАВСЕ0-9]{2}(?!\w)", re.I)
VIN = re.compile(rf"\bVIN[ :=№#—-]{{1,8}}([{UPPER}0-9$]{{10,13}} ?[{UPPER}0-9]{{4,7}})\b")
LICENSE = re.compile(r"(?<!\w)[АВЕКМНОРСТУХABEKMHOPCTYX0][0-9ОOЗ]{3}[АВЕКМНОРСТУХABEKMHOPCTYX0]{2}"
                     r" ?\d{2,3}\b")
VEHICLE = re.compile(r"\b(?:VIN|госномер|машин[аыу]|регистрационн\w* знак|автомобил\w*|plate)\b", re.I)
TITLE = re.compile(r"\b[ПMN][ТT][CС]\)?[ :=№#—-]{1,6}(\d{15}|\d{2} [A-ZА-Я]{2} \d{6})\b")
SWIFT = re.compile(rf"(?<!\w)[{UPPER}]{{4}}[{UPPER}0-9]{{4}}(?:[{UPPER}0-9]{{3}})?(?!\w)")
BANKING = re.compile(r"\b(?:бик|банк[аеу]?|корсч[её]т|swift|bic|bank)\b", re.I)
ACCOUNT = re.compile(rf"(?<!\w)(?:[{UPPER}0-9]{{2}}|№)\d{{2}}(?: ?[{UPPER}\d]{{4}}){{2,7}}"
                     rf"(?: ?[{UPPER}\d]{{1,3}})?\b")
INTERNATIONAL = re.compile(r"\b(?:[I1Т][BВ][AА][NМП]|ибан|международн\w+ перевод\w*|иностранн\w+ сч[её]т)\b", re.I)
ORG = re.compile(r"""(?<!\w)(?:[0ОO]{3}|[ПЗОO]?[АA][ОO0]) +[«"][^"«»\r\n]{2,76}[»"]""")
TOKEN = re.compile(r"\b(?:ключ [АA][РP][IТ1!]|api (?:key|token)|access token)"
                   r"[ :=\[\-]{1,5}([\w.-]{2,18} ?[\w.-]{0,16} ?[a-z0-9_-]{14,100})\b", re.I)


def cards(t):
    if not CARD.search(t):
        return
    for p, k in ((PIN, "КАРТА_PIN"), (PAN, "КАРТА_PAN"), (CVV, "КАРТА_CVV")):
        for m in p.finditer(t):
            area = t[max(0, m.start()-90):m.end()+32]
            if (not CARD.search(area) or evidence.SERVICE.search(area)
                    or (k == "КАРТА_PIN" and OTP.search(area))):
                continue
            if k == "КАРТА_PAN" and re.search(r"\b(?:заказ\w*|договор\w*|сч[её]т\w*|order|invoice)\b",
                                             t[max(0, m.start()-35):m.start()], re.I):
                continue
            yield *m.span(1), k


def banking(t):
    for m in ACCOUNT.finditer(t):
        value = m[0].replace(" ", "")
        if (INTERNATIONAL.search(t[max(0, m.start()-55):m.start()]) and not value.isdigit()
                and sum(c.isdigit() for c in value) >= 9 and 13 <= len(value) <= 34):
            yield *m.span(), "IBAN"
    for m in SWIFT.finditer(t):
        prefix = t[max(0, m.start()-82):m.start()]
        if BANKING.search(prefix) and (re.search(r"\d", m[0]) or m[0].endswith("XXX")):
            yield *m.span(), "SWIFT"
    for m in PAY.finditer(t):
        prefix = t[max(0, m.start()-102):m.start()]
        if ty.PAY.search(prefix) and not ty.NOT_PAY.search(prefix):
            yield *m.span(), "ЗАРПЛАТА"


def structured(t):
    for m in ORG.finditer(t):
        if re.search(r"банк|bank", m[0], re.I):
            yield *m.span(), "БАНК"
        else:
            yield *m.span(), "ОРГАНИЗАЦИЯ"
    for m in VIN.finditer(t):
        if len(m[1].replace(" ", "")) == 17 and re.search(r"\d", m[1]):
            yield *m.span(1), "VIN"
    for m in LICENSE.finditer(t):
        if VEHICLE.search(t[max(0, m.start()-68):m.end()+48]) and not m[0].replace(" ", "").isdigit():
            yield *m.span(), "ГОСНОМЕР"
    for m in TITLE.finditer(t):
        if VEHICLE.search(t[max(0, m.start()-130):m.end()+80]):
            yield *m.span(1), "ПТС"
    for m in TOKEN.finditer(t):
        if any(c.isdigit() for c in m[1]) and re.search(r"[a-z]", m[1], re.I):
            yield *m.span(1), "ТОКЕН"
    for m in MAC.finditer(t):
        if re.search("[A-FАВСЕ]", m[0], re.I) or re.search(r"\b[МM][АA][СC]\b", t[max(0,m.start()-40):m.start()], re.I):
            yield *m.span(), "MAC"


GROUPS = {"cards": cards, "banking": banking, "structured": structured}


def extend(text, predictions, skip=None):
    t = text.translate(ty.TRANSLATION)
    candidates = ((g, span) for g, fn in GROUPS.items() if g != skip for span in fn(t)
                  if not evidence.unrelated(t, *span) and not ty.REJECT.search(t[max(0,span[0]-40):span[0]]))
    return pairs.apply(text, predictions, candidates, skip="labels")
