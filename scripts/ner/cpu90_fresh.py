"""Fresh synthetic documents annotated from the contest class guide."""


def _document(case_id, family, *pieces):
    """Assemble original text and record the location of each marked value."""
    text = ""
    entities = []
    for piece in pieces:
        if isinstance(piece, str):
            text += piece
        else:
            kind, value = piece
            start = len(text)
            text += value
            entities.append({"start": start, "end": len(text), "type": kind})
    return {"id": case_id, "text": text, "entities": entities, "family": family}


def generate():
    yield _document(
        "profile-ru", "correspondence",
        "Здравствуйте! Пришлите, пожалуйста, черновик анкеты для\n",
        ("ФАМИЛИЯ", "Луностволовой"), " ",
        ("ИМЯ", "Таисии"), " ", ("ОТЧЕСТВО", "Андреевны"), ".\n",
        "Она родилась ", ("ДАТА_РОЖДЕНИЯ", "6 ноября 1994 года"), " в ",
        ("МЕСТО_РОЖДЕНИЯ", "посёлке Лунные Пруды"), ".\n",
        "Номер для обратного звонка: ", ("ТЕЛЕФОН", "+1 (202) 555-0143"), ".",
    )
    yield _document(
        "shipping-ru", "correspondence",
        "Чертёж отправьте по следующему адресу.\n",
        ("ИНДЕКС", "000672"), ", ", ("СТРАНА", "Россия"), ", ",
        ("МЕСТОПОЛОЖЕНИЕ", "Северная область"), "\n",
        ("ГОРОД", "г. Звездолуг"), ", ", ("УЛИЦА", "пер. Медных Теней"), ", ",
        ("ДОМ_КВАРТИРА", "д. 17Б, корп. 4, кв. 8"), ".\n",
        "Коробку оставьте на лестничной площадке.",
    )
    yield _document(
        "helpdesk-en", "correspondence",
        "Subject: Temporary training access\n\n",
        "Please sign in as ", ("ЛОГИН", "moss.nebula_47"),
        " with password ", ("ПАРОЛЬ", "Quiz!Violet_83"), ".\n",
        "The training portal is ", ("URL", "https://portal.example.invalid/start"),
        ".\n",
        "Send any screenshots to ", ("EMAIL", "training@fields.example.invalid"), ".",
    )
    yield _document(
        "receipt-ru", "table",
        "ОБЕЗЛИЧЕННЫЙ МАКЕТ БАНКОВСКОЙ ФОРМЫ\n",
        "Банк                | ", ("БАНК", "АО «Банк Янтарной Луны»"), "\n",
        "БИК                 | ", ("БИК", "049998731"), "\n",
        "Корр. счёт          | ", ("КОРР_СЧЕТ", "30101810790009999731"), "\n",
        "Расч. счёт компании | ", ("РАСЧЕТНЫЙ_СЧЕТ", "40702810490000998176"), "\n",
        "Личный счёт клиента | ", ("СЧЕТ", "40817810690000991357"),
    )
    yield _document(
        "payments-en", "table",
        "Mock cross-border payment sheet\n",
        "Beneficiary IBAN     : ", ("IBAN", "GB39 ZZZZ 0000 0000 3567 81"), "\n",
        "Receiving bank SWIFT : ", ("SWIFT", "ZZZZGB2AXXX"), "\n",
        "Номер ЭСП            : ", ("ЭСП", "200-5821904346"),
    )
    yield _document(
        "card-ru", "dialogue",
        "— Назовите номер карты для симулятора, он начинается на 5555.\n",
        "— Полный номер карты — ", ("КАРТА_PAN", "5555 5555 5555 4444"), ".\n",
        "— Срок действия и CVC2 для этой же карты?\n",
        "— Срок действия ", ("КАРТА_СРОК", "08/31"), ", CVC2 — ",
        ("КАРТА_CVV", "763"), ".\n",
        "— В демонстрационной анкете ещё указан PIN карты ",
        ("КАРТА_PIN", "8746"), ".",
    )
    yield _document(
        "fleet-ru", "table",
        "Учётная карточка машины\n",
        "VIN           ", ("VIN", "XTA8M41J6RZ000817"), "\n",
        "Серия и номер ПТС    ", ("ПТС", "89 УХ 407812"), "\n",
        "Госномер             ", ("ГОСНОМЕР", "Т471УМ 799"), "\n",
        "Полис ОСАГО          ", ("ОСАГО", "ХХХ-5801273649"), "\n",
        "Водительское удостоверение\n",
        "Серия ВУ      ", ("ВУ_СЕРИЯ", "98 УА"), "   Номер ВУ      ",
        ("ВУ_НОМЕР", "746039"),
    )
    yield _document(
        "identity-ru", "dialogue",
        "— Что в макете стоит в строке «Паспорт РФ»?\n",
        "— Серия ", ("ПАСПОРТ_СЕРИЯ", "91 43"), " № ",
        ("ПАСПОРТ_НОМЕР", "620841"), ".\n",
        "— А кем выдан и какой код подразделения?\n",
        "— ", ("ПАСПОРТ_КЕМ_ВЫДАН", "Отделом МВД России по району Звёздных Лугов"),
        ", код ", ("ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "999-964"), ".\n",
        "— Запишите ещё СНИЛС, пожалуйста: ", ("СНИЛС", "174-269-832 01"), ".",
    )
    yield _document(
        "employer-ru", "prose",
        "Её приняли в ", ("ОРГАНИЗАЦИЯ", "ООО «Медная Гравитация»"),
        " на должность\n",
        ("ДОЛЖНОСТЬ", "старшего инженера по оснастке"), ". Зарплату согласовали в ",
        ("ЗАРПЛАТА", "137 500 ₽ в месяц"), ".\n",
        "Компания работает в отрасли «", ("ОТРАСЛЬ", "приборостроение"),
        "».\n",
        "В карточке юрлица указаны ИНН ", ("ИНН_ЮЛ", "9909865738"),
        " и ОГРН ", ("ОГРН", "1269900864727"), ".",
    )
    yield _document(
        "signature-ru", "correspondence",
        "В черновике отчёта прошу заменить ИНН физлица на ",
        ("ИНН_ФЛ", "990981437295"), ".\n",
        "Спасибо,\n",
        ("ИМЯ", "Артём"), " ", ("ФАМИЛИЯ", "Полусветов"),
    )
    yield _document(
        "routing-en", "log",
        "[trace] connecting from ip=", ("IP", "192.0.2.47"), " over Ethernet\n",
        '[trace] interface mac="', ("MAC", "02:1D:77:BF:C0:5A"), '"\n',
        '[http] cookie="', ("COOKIE", "sid=nebula39_fadedmoss"), '"\n',
        "Authorization: Bearer ", ("ТОКЕН", "training_xQ5rV2dy8wzT0BR7pkK6L4nE"),
        "\n[warn] returning HTTP 403",
    )
    yield _document(
        "survey-en", "prose",
        "The observer saved the meeting point at ",
        ("ГЕОЛОКАЦИЯ", "0.284615, -141.726093"), ".\n",
        "The transcription came back signed by ",
        ("ИМЯ", "Phoebe"), " ", ("ФАМИЛИЯ", "Thimblebrook"), ".",
    )
    yield _document(
        "negative-ru", "negative",
        "На учебном стенде 12 ячеек. Откройте отсек № 437981 и нажмите\n",
        "треугольную кнопку. Дата следующего занятия — 28.04.2031.\n",
        "Тестовый код из SMS: 4061.",
    )
    yield _document(
        "negative-dialogue-ru", "negative",
        "— Вы записали мой пароль и адрес?\n",
        "— Мы оставили оба поля пустыми. Я отмечу это в черновике.",
    )
    yield _document(
        "negative-en", "negative",
        "Early draft\n",
        "Use the password box on the left. Leave the session cookie field blank.\n",
        "We need three samples of each size, including 12/24 inch.",
    )
