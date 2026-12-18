"""Remove identifiers that belong to commerce, logistics and stock records."""
import re

import cpu90_typography as ty


# A caption must name the identifier's own field.  Avoid a free context
# window, because an invoice can also contain real banking requisites.
CAPTION = (
    r"(?:номер|код|идентификатор) (?:заказа(?: в приложении)?|заявки|бандероли|посылки|"
    r"пересылки|отправления|отгрузки|упаковочного листа|вагона|покупки|брони|"
    r"уведомления|операции(?: возврата)?|копии|лота|партии|платежа)"
    r"|(?:инвентарн\w*|товарн\w*) (?:код(?:ом|а)?|номер(?:ом|а)?)(?: из старой базы)?"
    r"|(?:(?:заводской )?серийный|заводской) номер(?: (?:детали|изделия|оборудования|станка|аппарата))?"
    r"|трек(?:[ -]?номер)? (?:посылки|бандероли|отправления)"
    r"|отправление|отслеживание отправления|артикул(?:а|ом|е)?|(?:товарный )?штрих[ -]?код(?: отправления)?"
    r"|фискальный признак|подтверждение платежа|операция в реестре|транзакция"
    r"|бронь(?: на пересылку)?|брони|заказ(?:а|е)?|кассовый чек|квитанци[яию](?: номер)?"
    r"|(?:номер )?накладн(?:ая|ую)|номер накладной|номер (?:выставленного )?сч[её]та на оплату"
    r"|акт (?:сверки|пересч[её]та)|индекс серии|метка секции|товарная позиция"
    r"|ячейк[ауи] (?:на складе|склада)(?: (?:сохранили|указали))?"
    r"|поступление под номером"
    r"|(?:purchase |sales |shipping |delivery |payment |equipment )?"
    r"(?:order|invoice|transaction|receipt|shipment|batch|tracking|consignment|booking|barcode)"
    r"(?: (?:ref(?:erence)?|number|id|code|no\.?))?"
    r"|(?:shipping|stockroom|inventory|batch) reference|book number|handling code|confirmation number"
    r"|(?:inventory|product|part|equipment|serial) (?:number|code|id)|sku"
)
# Values must be identifier-like, even when OCR tags only part of the code.
# Grouped digits are included for invoices that resemble card numbers.
VALUE = r"(?:\d{2,4}(?: \d{2,4}){2,5}|(?=[\w-]{0,63}\d)[\w][\w-]{2,63})"
DELIMITER = r"[»\"']?(?:[ \t]{0,12}(?:[:=|—№#-]|\r?\n)[ \t]{0,12}|[ \t]{1,12})(?:[«\"'\[][ \t]{0,4})?"
FORWARD = re.compile(
    rf"(?<![\w-])(?:{CAPTION})(?: (?:is|was|shows|reads|равен|указан|присвоен))?"
    rf"{DELIMITER}(?P<value>{VALUE})(?![\w-])", re.I,
)
REVERSE = re.compile(
    rf"(?<![\w-])(?P<value>{VALUE})(?![\w-])[\"»']? +"
    r"(?:in the (?:tracking|order|shipment|invoice|inventory) field"
    r"|в поле (?:отслеживания|номера заказа|номера отправления))\b", re.I,
)
LABEL = re.compile(rf"(?:{CAPTION})", re.I)
CODE = re.compile(VALUE, re.I)


IDENTIFIERS = {
    "ИНН_ФЛ", "ИНН_ЮЛ", "ОГРН", "БИК", "СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ", "КОРР_СЧЕТ",
    "IBAN", "SWIFT", "КАРТА_PAN", "ЭСП", "ПАСПОРТ_НОМЕР", "ПАСПОРТ_СЕРИЯ",
    "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "ВУ_НОМЕР", "ВУ_СЕРИЯ", "ПТС", "VIN",
    "ГОСНОМЕР", "ОСАГО", "ТЕЛЕФОН", "СНИЛС", "ИНДЕКС",
}


def valid(value):
    return any(c.isdigit() for c in value) and bool(CODE.fullmatch(value))


def columns(text):
    """Use only aligned semicolon rows with two explicit reference captions."""
    schema = None
    for line in re.finditer(r"[^\r\n]+", text):
        cells = list(re.finditer(r"[^;]+", line[0]))
        names = [cell[0].strip() for cell in cells]
        if schema and len(names) == len(schema) and len(cells) == line[0].count(";") + 1:
            if all(not negative or valid(name) for name, negative in zip(names, schema)):
                for cell, name, negative in zip(cells, names, schema):
                    if negative:
                        start = line.start() + cell.start() + len(cell[0]) - len(cell[0].lstrip())
                        yield start, start + len(name)
                continue
        schema = [bool(LABEL.fullmatch(name)) for name in names]
        if sum(schema) < 2 or len(cells) != line[0].count(";") + 1:
            schema = None


def extend(text, predictions):
    result = set(predictions)
    if not any(k in IDENTIFIERS for _, _, k in result):
        return result
    normalized = text.translate(ty.TRANSLATION)
    spans = list(columns(normalized))
    for pattern in (FORWARD, REVERSE):
        for m in pattern.finditer(normalized):
            # A caption such as "address on invoice" describes the address.
            if re.search(r"\b(?:адрес\w*|индекс|address|postal code|zip)(?: (?:в|на|из|on|in|from|of|the)){0,3} $",
                         normalized[max(0,m.start()-38):m.start()],re.I):
                continue
            if valid(m["value"]):
                spans.append(m.span("value"))
    return {(a, b, k) for a, b, k in result
            if k not in IDENTIFIERS or not any(i <= a < b <= j for i, j in spans)}
