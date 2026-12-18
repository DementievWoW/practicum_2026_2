"""Deterministic RU/EN application-form hard contrasts, using only stdlib.

Client IDs, foreign passports, OMS policies, STS certificates and Russian
international passports have no class in the supplied schema. They must not
inherit the labels for domestic passports, OSAGO or PTS from their appearance.
All values below are invented, explicitly non-operational fixture data.
"""

from collections.abc import Iterator

# Each row defines a semantic contrast, not merely a different spelling.
# {value} is the sole entity slot; all other fields contain workflow metadata.
_FAMILIES = (
    (
        "passport_number_client_id", "ПАСПОРТ_НОМЕР", "passport_number",
        "Документ заявителя / identity: внутренний паспорт РФ; номер={value}",
        "Учёт заявителя / customer: ID клиента={value}; это не реквизит документа",
    ),
    (
        "passport_number_foreign", "ПАСПОРТ_НОМЕР", "passport_number",
        "Тип удостоверения / document type: внутренний паспорт РФ; номер={value}",
        "Тип удостоверения / document type: паспорт иностранного государства; номер={value}",
    ),
    (
        "token_international_passport", "ТОКЕН", "international_number",
        "Доступ к заявлению / API access: ключ доступа к сервису={value}",
        "Паспортные данные / identity details: серия и номер загранпаспорта РФ={value}",
    ),
    (
        "passport_number_scanner", "ПАСПОРТ_НОМЕР", "passport_number",
        "Источник / source: документ заявителя; номер внутреннего паспорта РФ={value}",
        "Источник / source: оборудование приёмной; серийный номер сканера={value}",
    ),
    (
        "passport_series_printer", "ПАСПОРТ_СЕРИЯ", "passport_series",
        "Реквизиты / details: серия внутреннего паспорта РФ={value}; номер не заполнен",
        "Реквизиты / details: серийный номер принтера={value}; документов здесь нет",
    ),
    (
        "passport_unit_catalog", "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "unit_code",
        "Выдача / issuance: код подразделения, выдавшего внутренний паспорт РФ={value}",
        "Комплектация / inventory: каталожный номер пластикового лотка={value}",
    ),
    (
        "driver_number_client_id", "ВУ_НОМЕР", "driver_number",
        "Приложение / attachment: водительское удостоверение; номер={value}; серия не заполнена",
        "Карточка / customer record: ID клиента={value}; водительских документов нет",
    ),
    (
        "driver_series_camera", "ВУ_СЕРИЯ", "driver_series",
        "Приложение / attachment: серия водительского удостоверения={value}; номер не заполнен",
        "Оснащение / equipment: серийный номер камеры для съёмки бланков={value}",
    ),
    (
        "pts_sts", "ПТС", "vehicle_document",
        "Транспорт / vehicle: паспорт транспортного средства (бумажный ПТС)={value}",
        "Транспорт / vehicle: свидетельство о регистрации транспортного средства (СТС)={value}",
    ),
    (
        "pts_laminator", "ПТС", "vehicle_document",
        "Предъявлено / submitted: серия и номер бумажного ПТС={value}",
        "Инвентарь / inventory: серийный номер ламинатора={value}",
    ),
    (
        "card_pan_oms", "КАРТА_PAN", "pan",
        "Оплата / payment: номер банковской карты (PAN)={value}; списание отключено",
        "Медицинское приложение / health attachment: номер полиса ОМС={value}",
    ),
    (
        "login_client_id", "ЛОГИН", "account",
        "Доступ к форме / sign-in: логин заявителя={value}; вход отключён",
        "Реестр / registry: ID клиента={value}; не используется для входа",
    ),
    (
        "password_safe_serial", "ПАРОЛЬ", "secret",
        "Доступ / access: пароль учётной записи заявителя={value}; проверка отключена",
        "Имущество / assets: серийный номер сейфа для чистых бланков={value}",
    ),
    (
        "token_reader_serial", "ТОКЕН", "token",
        "Интеграция / API access: ключ доступа к сервису подачи заявлений={value}",
        "Оснащение / equipment: серийный номер считывателя паспортов={value}",
    ),
    (
        "vin_terminal_serial", "VIN", "vin",
        "Транспорт / vehicle: идентификационный номер автомобиля, VIN={value}",
        "Приёмная / reception: серийный номер терминала электронной очереди={value}",
    ),
    (
        "company_inn_client_id", "ИНН_ЮЛ", "company_inn",
        "Заявитель / applicant: юридическое лицо; ИНН организации={value}",
        "Заявитель / applicant: юридическое лицо; ID клиента во внутреннем реестре={value}",
    ),
    (
        "person_inn_client_id", "ИНН_ФЛ", "person_inn",
        "Заявитель / applicant: физическое лицо; ИНН физического лица={value}",
        "Заявитель / applicant: физическое лицо; ID клиента во внутреннем реестре={value}",
    ),
    (
        "ogrn_shredder_serial", "ОГРН", "ogrn",
        "Регистрация / registration: основной государственный регистрационный номер организации, ОГРН={value}",
        "Имущество / assets: серийный номер уничтожителя бумажных заявлений={value}",
    ),
    (
        "esp_client_id", "ЭСП", "esp",
        "Платёжное приложение / payment attachment: номер электронного средства платежа={value}",
        "Учёт / customer registry: ID клиента={value}; платёжным реквизитом не является",
    ),
    (
        "osago_binding_serial", "ОСАГО", "osago",
        "Страховое приложение / insurance attachment: серия и номер полиса ОСАГО={value}",
        "Оснащение / equipment: серийный номер переплётной машины для заявлений={value}",
    ),
)

_FORMS = (
    "Заявление / Application на открытие учебной карточки",
    "Заявление / Application на исправление учебной анкеты",
    "Заявление / Application на выдачу учебного дубликата",
    "Заявление / Application на перенос учебной записи",
    "Заявление / Application на закрытие учебной карточки",
)

_WORKFLOWS = (
    "Канал / channel: бумажная форма; действие / action: предварительная проверка",
    "Канал / channel: электронная форма; действие / action: сверка вложений",
    "Канал / channel: окно приёма; действие / action: ручной ввод",
    "Канал / channel: черновик анкеты; действие / action: проверка заполнения",
    "Канал / channel: архивный макет; действие / action: повторный просмотр",
)


def _literal(kind: str, variant: int) -> str:
    """Use reserved-looking zero prefixes or overt DEMO/non-format markers."""
    number = variant + 1
    if kind in ("passport_number", "driver_number"):
        return f"0000{number:02d}"
    if kind == "passport_series":
        return f"00 {number:02d}"
    if kind == "unit_code":
        return f"000-{number:03d}"
    if kind == "driver_series":
        return f"00 Т{chr(ord('А') + variant)}"
    if kind == "vehicle_document":
        return f"00 ТТ {number:06d}"
    if kind == "pan":
        return f"0000 0000 0000 {number:04d}"
    if kind == "account":
        return f"DEMO-NOLOGIN-{number:02d}"
    if kind == "secret":
        return f"DEMO-NOT-A-PASSWORD!{number:02d}"
    if kind == "token":
        return f"DEMO-REVOKED-NOT-A-KEY-{number:02d}"
    if kind == "international_number":
        return f"00{number:07d}"
    if kind == "vin":
        # Q is forbidden in a real VIN, making the mock unmistakably invalid.
        return f"DEMOQ{number:012d}"
    if kind == "company_inn":
        return f"000000{number:04d}"
    if kind == "person_inn":
        return f"00000000{number:04d}"
    if kind == "ogrn":
        return f"000000000{number:04d}"
    if kind == "esp":
        return f"000-{number:010d}"
    if kind == "osago":
        return f"ТСТ-{number:010d}"
    raise ValueError(f"Unknown literal kind: {kind}")


def pairs() -> Iterator[tuple[str, str, str]]:
    """Yield exactly 500 (family, positive, contrast) triples, without I/O.

    Every pair shares one literal, marked only in its positive context. Neither
    document metadata nor family names are injected as artificial sample IDs.
    The remaining fields describe workflow, not additional named entities.
    """
    for family, label, kind, positive, contrast in _FAMILIES:
        for form_index, form in enumerate(_FORMS):
            for workflow_index, workflow in enumerate(_WORKFLOWS):
                value = _literal(kind, form_index * len(_WORKFLOWS) + workflow_index)
                header = (
                    "СИНТЕТИЧЕСКИЙ НЕРАБОЧИЙ МАКЕТ / SYNTHETIC INVALID FIXTURE.\n"
                    "Все значения выдуманы; реальные лица и документы отсутствуют; "
                    "вход, платежи и проверка реквизитов невозможны.\n"
                    f"Форма / form: {form}.\n{workflow}.\n"
                )
                yield (
                    family,
                    header + positive.format(value=f"[[{label}|{value}]]"),
                    header + contrast.format(value=value),
                )
