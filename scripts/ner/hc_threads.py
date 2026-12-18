"""Synthetic, context-sensitive NER pairs in three-to-six-turn threads.

All personal details and credentials below are invented fixtures. Country
codes denote public ISO codes, not information about an actual customer.
Only the final clarification determines the interpretation of the earlier
literal; annotation records that resolved interpretation, not a local guess.
"""

import re
from collections import Counter

_SURNAMES = (
    "Туманолистов", "Искролугов", "Ветросклонов", "Рососветов", "Звездомшинов",
)
_NAMES = ("Миролесь", "Зорелин", "Ветролад", "Тихозор", "Яснолесь")
_PATRONYMICS = (
    "Миролесьевич", "Зорелинович", "Ветроладович", "Тихозорович", "Яснолесьевич",
)
_CITIES = ("Туманолесье", "Искролужье", "Ветросклоние", "Рососветье", "Звездомшие")
_STREETS = (
    "переулок Туманных Листьев", "улица Искровых Лугов",
    "проезд Ветряных Склонов", "бульвар Росных Огней", "аллея Звездного Мха",
)
_CLIENT_CODES = ("moss~Cedar!", "reed~Amber!", "fern~Slate!", "sedge~Opal!", "briar~Flint!")
_SIX_DIGITS = ("731604", "842715", "953826", "164937", "275048")
_FOUR_DIGITS = ("6307", "7418", "8529", "9630", "1741")

# family, literals, positive class, contrast class (None means no entity),
# topic RU/EN, positive clarification RU/EN, contrast clarification RU/EN.
_FAMILIES = (
    (
        "surname_catalogue", _SURNAMES, "ФАМИЛИЯ", None,
        "Сверяю анкету с каталогом отделок: после склейки колонок непонятно, откуда взята подпись.",
        "I am reconciling an intake form with a finish catalogue; the merged export lost the column boundaries.",
        "Подпись взята из графы фамилии заявителя. Это человек, а не название отделки; перенеси в анкету без изменения написания.",
        "It came from the applicant's family-name field. It identifies the person, not a finish; preserve the spelling in the intake form.",
        "Это произвольное название оттенка в палитре, не фамилия и не ссылка на человека. В анкету оно попало из соседнего каталога.",
        "It is an arbitrary palette shade label, not a surname or a reference to a person. The adjacent catalogue contaminated the form export.",
    ),
    (
        "given_name_style", _NAMES, "ИМЯ", None,
        "После переноса из макета в анкету осталась одна подпись; нужно отделить сведения о посетителе от настроек верстки.",
        "A label survived the transfer from the layout mockup into the visitor form; we need to separate visitor details from typography settings.",
        "Это личное имя посетителя из заполненной анкеты, не псевдоним стиля. Фамилии в этом фрагменте вообще нет.",
        "This is the visitor's given name from the completed form, not a style alias. There is no family name in this excerpt.",
        "Это придуманное название стиля абзаца. Оно не обозначает человека, а анкета здесь лишь пример расположения блоков.",
        "This is an invented paragraph-style label. It denotes no person; the form is only a layout example.",
    ),
    (
        "patronymic_as_surname", _PATRONYMICS, "ОТЧЕСТВО", "ФАМИЛИЯ",
        "У анкеты отрезан левый край с подписями полей; по одному окончанию слова порядок частей имени не восстановить.",
        "The left edge of the form, including its field labels, was cropped; a word ending alone cannot establish the name-part order.",
        "Нашлась исходная форма: это отчество заявителя, записанное отдельным полем после личного имени; фамилия была в другой строке.",
        "The source form turned up: this is the applicant's patronymic, in a separate field after the given name; the surname was elsewhere.",
        "По исходной форме это именно наследуемая фамилия заявителя, несмотря на окончание. Поле отчества у этого человека пустое.",
        "The source form identifies this as the applicant's inherited family name despite its ending. This person's patronymic field is empty.",
    ),
    (
        "surname_or_login", _SURNAMES, "ФАМИЛИЯ", "ЛОГИН",
        "Копия обращения содержит подпись рядом с формой входа, но граница между профилем и учетной записью пропала.",
        "The support copy has a label beside the sign-in form, but the boundary between the personal profile and the account section vanished.",
        "Восстановили границу: это фамилия владельца профиля. Для входа используется другое значение, которого в переписке нет.",
        "We restored the boundary: this is the profile owner's surname. Sign-in uses a different value that is absent from this thread.",
        "Восстановили границу: это точный логин для входа. На фамилию он только похож; никаких сведений о фамилии здесь нет.",
        "We restored the boundary: this is the exact sign-in username. Its surname-like appearance supplies no information about the owner's name.",
    ),
    (
        "given_name_or_login", _NAMES, "ИМЯ", "ЛОГИН",
        "В письме рядом оказались приветствие и инструкция ко входу; строка между ними осталась без пояснения.",
        "The email merged a greeting with sign-in instructions; the line between them retained no explanation of its purpose.",
        "Автор подтвердил: так зовут адресата, это его личное имя для обращения. Учетные данные он в письме не сообщал.",
        "The author confirmed that this is the recipient's given name for the greeting. No account credentials were supplied in the email.",
        "Автор подтвердил: строку нужно вводить в поле username. Это выбранный логин, не личное имя адресата.",
        "The author confirmed that the line belongs in the username box. It is the chosen login, not the recipient's given name.",
    ),
    (
        "patronymic_or_login", _PATRONYMICS, "ОТЧЕСТВО", "ЛОГИН",
        "Импорт объединил расширенную анкету с настройками входа; длинное слово сохранилось, а заголовок потерялся.",
        "The import combined the extended personal form with sign-in settings; the long word survived but its heading did not.",
        "В бумажной анкете это отчество посетителя. Его надо вернуть в состав ФИО, не использовать для аутентификации.",
        "On the paper form it is the visitor's patronymic. Restore it to the personal-name section, not the authentication settings.",
        "В настройках это самостоятельно выбранное имя учетной записи. Оно служит логином; отчества владельца мы не знаем.",
        "In the settings it is a self-chosen account name used for login. We do not know the owner's patronymic.",
    ),
    (
        "address_city_or_location", _CITIES, "ГОРОД", "МЕСТОПОЛОЖЕНИЕ",
        "В длинной заявке перемешались доставка и заметки о поездке; название сохранилось без соседних полей.",
        "The long request interleaved delivery details with travel notes; the place name survived without its surrounding fields.",
        "Смотрю исходную заявку: это населенный пункт в адресе получателя, именно поле города. Про поездку эта строка ничего не говорит.",
        "The original request places this settlement in the recipient's postal address, specifically the city field. This line is not a travel note.",
        "В исходнике человек лишь рассказывает, где пересел на автобус. Это географическое место вне адреса, доставки туда не будет.",
        "In the source, the person only describes where they changed buses. This is a geographical place outside any address; nothing is being delivered there.",
    ),
    (
        "address_city_or_birthplace", _CITIES, "ГОРОД", "МЕСТО_РОЖДЕНИЯ",
        "У двух разделов анкеты одинаковые подсказки про населенный пункт; после выгрузки исчезли названия разделов.",
        "Two sections of the form share a settlement prompt; the export dropped the section titles, leaving the intended field unclear.",
        "Подняли оригинал: строка относится к текущему почтовому адресу, к городу доставки. Родился заявитель в другом месте.",
        "The original puts this line in the current mailing address, as the delivery city. The applicant was born somewhere else.",
        "Подняли оригинал: строка находится в графе места рождения заявителя. Ни его нынешнего адреса, ни города доставки здесь нет.",
        "The original places this line in the applicant's place-of-birth field. It supplies neither a current address nor a delivery city.",
    ),
    (
        "street_or_heading", _STREETS, "УЛИЦА", None,
        "К письму приложили карточку доставки и лист с оглавлением; при распознавании одна строка осталась между ними.",
        "The email attached a delivery card and a contents page; OCR left one line stranded between the two documents.",
        "По снимку видно: это уличная часть адреса получателя. Взята из карточки доставки, а к оглавлению не относится.",
        "The image confirms that this is the street component of the recipient's address. It comes from the delivery card, not the contents page.",
        "По снимку видно: это образный заголовок главы в сборнике, не название реальной или вымышленной улицы. Адресных сведений строка не содержит.",
        "The image confirms that this is a figurative chapter heading, not the name of any real or fictional street. The line contains no address details.",
    ),
    (
        "house_or_revision", ("12/7", "24/9", "36/2", "48/5", "61/8"), "ДОМ_КВАРТИРА", None,
        "В ответ вложены адресная карточка и журнал правок; короткая дробная запись оказалась без названия столбца.",
        "The reply includes an address card and an edit log; a short slash-separated entry lost its column heading during extraction.",
        "Восстановили столбец: это номер дома с дробью в адресе получателя, единый адресный компонент, а не номер редакции.",
        "The restored column shows a house number with a slash in the recipient's address, one address component rather than a revision reference.",
        "Восстановили столбец: это отношение числа принятых правок к числу замечаний в журнале, не дом, квартира, дата или реквизит.",
        "The restored column shows the ratio of accepted edits to review comments in the log, not a house, apartment, date, or personal identifier.",
    ),
    (
        "postcode_or_quantity", _SIX_DIGITS, "ИНДЕКС", None,
        "Распознавание соединило адресный ярлык со складским отчетом; числовая ячейка читается, а ее назначение нет.",
        "OCR joined a mailing label to an inventory report; the numeric cell is legible but its purpose is not.",
        "Это шестизначный почтовый индекс получателя в адресном ярлыке. Не количество изделий: складская таблица начинается ниже.",
        "This is the recipient's six-digit postal code on the mailing label. It is not a product count; the inventory table starts below it.",
        "Это количество изготовленных прокладок в штуках за весь цикл. Адресный ярлык закончился выше; число не является чьим-либо кодом.",
        "This is the number of gaskets produced over the whole run. The mailing label ended above it; the number is not anyone's identifier.",
    ),
    (
        "country_or_language", ("DE", "FR", "IT", "ES", "PT"), "СТРАНА", None,
        "В настройках заявки есть направление доставки и язык интерфейса; после копирования осталась только короткая буквенная запись.",
        "The request settings include both a delivery destination and an interface language; copying preserved only the short letter code.",
        "Запись взята из country: это ISO-код страны в адресе доставки. Язык интерфейса на этом экране не выбран.",
        "The entry comes from country: it is the ISO country code in the delivery address. No interface language was selected on that screen.",
        "Запись взята из выбора языка: регистр привели к верхнему при экспорте. Это язык интерфейса, не страна и не гражданство.",
        "The entry comes from the language selector, uppercased by the export. It specifies an interface language, not a country or citizenship.",
    ),
    (
        "house_or_card_pin", _FOUR_DIGITS, "ДОМ_КВАРТИРА", "КАРТА_PIN",
        "В старом обращении рядом лежат адресный блок и инструкция к карте; четыре цифры сохранились отдельно от подписи.",
        "An old request has an address block beside card instructions; four digits survived separately from their label.",
        "Это номер квартиры получателя из адресного блока. Не код домофона и не секрет карты; номер дома в копию не попал.",
        "This is the recipient's apartment number from the address block. It is neither an entry-panel code nor a card secret; the house number was omitted.",
        "Это постоянный PIN банковской карты владельца, используемый в банкомате. К адресу и одноразовым подтверждениям он не относится.",
        "This is the owner's permanent bank-card PIN used at an ATM. It has nothing to do with an address or a one-time confirmation.",
    ),
    (
        "client_code_or_login", _CLIENT_CODES, "ЛОГИН", None,
        "В клиентской карточке есть внутренний справочник и доступ в кабинет; экспорт не сохранил, к какому разделу относится строка.",
        "The customer card includes an internal directory and portal access; the export lost which section this string belongs to.",
        "Строка вводится в поле имени пользователя при входе в кабинет. Это действующий логин клиента, хотя внешне похож на внутренний код.",
        "The string is entered in the username box when signing into the portal. It is the customer's login, despite looking like an internal reference.",
        "Строка служит только внутренним кодом клиента в справочнике. Войти по ней нельзя; это не логин, не пароль и не ключ доступа.",
        "The string is only an internal customer reference in the directory. It cannot be used to sign in and is neither a login, password, nor access key.",
    ),
    (
        "client_code_or_password", _CLIENT_CODES, "ПАРОЛЬ", None,
        "Сотрудник переслал заметку о клиенте без заголовков; надо понять, относится строка к доступу или только к учету обращений.",
        "A staff member forwarded an unheaded customer note; we need to establish whether the string concerns access or merely request bookkeeping.",
        "Владелец подтвердил: это его текущий пароль для входа в кабинет, не имя пользователя. Учетный код хранится в другой графе.",
        "The owner confirmed that this is the current password for portal sign-in, not the username. The bookkeeping reference is stored elsewhere.",
        "Владелец подтвердил: это внутренний клиентский код для поиска обращения. Никакой аутентификации он не выполняет и секретом доступа не является.",
        "The owner confirmed that this is an internal customer reference for finding a request. It performs no authentication and is not an access secret.",
    ),
    (
        "client_code_or_token", _CLIENT_CODES, "ТОКЕН", None,
        "В переписке про интеграцию смешали служебный справочник клиентов и настройки авторизации; одна строка осталась без контекста.",
        "The integration thread mixed the internal customer directory with authorization settings; one string was left without its context.",
        "Это выданный клиенту API-ключ: его передают в заголовке авторизации, и сервер по нему разрешает доступ. Не справочный код.",
        "This is the API key issued to the customer: it is sent in the authorization header and the server grants access based on it. It is not a directory reference.",
        "Это непривилегированный внутренний код клиентской карточки. Сервер не принимает его для авторизации; токен в эту переписку не включали.",
        "This is an unprivileged internal customer-card reference. The server does not accept it for authorization; no access token was included in this thread.",
    ),
    (
        "client_code_or_card_pin", _FOUR_DIGITS, "КАРТА_PIN", None,
        "В обращении о карте сохранилась числовая строка из вложения; подпись могла относиться как к клиенту, так и к операциям доступа.",
        "A card-related request retained a numeric line from an attachment; its missing label could concern the customer record or access operations.",
        "Во вложении это постоянный PIN банковской карты для банкомата. Не одноразовый код и не идентификатор клиентской карточки.",
        "In the attachment this is the permanent bank-card PIN for ATM use. It is not a one-time code or a customer-record identifier.",
        "Во вложении это внутренний код клиента для поиска карточки в справочнике. Он ничего не разблокирует и к PIN карты отношения не имеет.",
        "In the attachment this is an internal customer reference for locating a directory record. It unlocks nothing and is unrelated to the card PIN.",
    ),
    (
        "client_code_or_passport_number", _SIX_DIGITS, "ПАСПОРТ_НОМЕР", None,
        "В анкете склеились реквизиты документа и внутренний учет клиента; серия в обрезанный фрагмент не попала.",
        "The form merged identity-document details with internal customer bookkeeping; the series was outside the cropped fragment.",
        "Проверили оригинал: это номер внутреннего паспорта гражданина РФ, без серии. Внутренний клиентский код указан в другом разделе.",
        "We checked the original: this is the number of the Russian domestic passport, excluding its series. The internal customer reference is in another section.",
        "Проверили оригинал: это внутренний клиентский код, не реквизит документа. Паспортные данные в данном фрагменте отсутствуют.",
        "We checked the original: this is an internal customer reference, not a document detail. The fragment contains no passport data.",
    ),
    (
        "client_code_or_licence_number", _SIX_DIGITS, "ВУ_НОМЕР", None,
        "Из заявки на проверку документов выгрузили только правую колонку; заголовки реквизитов и клиентского учета потерялись.",
        "Only the right-hand column of the document-check request was exported; the document-detail and customer-bookkeeping headings were lost.",
        "По полной заявке это шестизначный номер водительского удостоверения, отдельно от серии. Не номер клиентской карточки.",
        "The full request identifies this as the six-digit driving-licence number, separate from the series. It is not a customer-record reference.",
        "По полной заявке это внутренний клиентский код для очереди проверки. Ни номером водительского удостоверения, ни иным реквизитом документа он не является.",
        "The full request identifies this as an internal customer reference for the review queue. It is neither a driving-licence number nor any other document detail.",
    ),
    (
        "client_code_or_card_cvv", ("073", "184", "295", "306", "417"), "КАРТА_CVV", None,
        "В длинном обращении про оплату есть и справочник клиентов, и карточные поля; короткую числовую строку прислали отдельно.",
        "The long payment thread includes both a customer directory and card fields; a short numeric string was sent separately.",
        "Уточнение по оригиналу: это CVC2 банковской карты, код проверки ее подлинности. Внутренний код клиента к этой строке не относится.",
        "The source clarification identifies this as the bank card's CVC2 authenticity-check code. The internal customer reference is unrelated to this line.",
        "Уточнение по оригиналу: это внутренний клиентский код справочника, а не CVC, PIN или платежный реквизит. Карточные поля здесь пустые.",
        "The source clarification identifies this as an internal customer-directory reference, not a CVC, PIN, or payment detail. The card fields here are empty.",
    ),
)


def _thread(topic_ru, topic_en, value, resolution_ru, resolution_en, style):
    """Keep the decisive evidence late, including across language switches."""
    if style == 0:
        turns = (
            f"Клиент: {topic_ru} Пока не распределяйте по полям: вид строки может обмануть.",
            f"Поддержка: В спорной ячейке стоит {value}. Соседние строки не цитирую, чтобы не подменить исходный смысл догадкой.",
            f"Клиент: {resolution_ru} Это уточнение относится к ячейке из предыдущей реплики, а не ко всему вложению.",
        )
    elif style == 1:
        turns = (
            f"Customer: {topic_en} Please hold the field assignment until the source can be checked.",
            f"Support: The disputed cell contains {value}. Its typography alone is not enough to decide what it represents.",
            "Reviewer: The nearby text belongs to a different block. I have requested the uncropped source rather than inheriting that block's heading.",
            f"Customer: {resolution_en} Apply this clarification to the quoted cell only; the neighbouring block remains separate.",
        )
    elif style == 2:
        turns = (
            f"Клиент: {topic_ru} Please do not infer a field from the spelling alone.",
            "Support: I will keep the source order; the missing heading matters more than the visual pattern. Can the original be recovered?",
            f"Клиент: Дословное содержимое ячейки: {value}. Это вся запись, без сокращения начала или конца.",
            "Reviewer: Original recovered. The apparent connection to the adjacent block was an export artefact; waiting for the owner's clarification.",
            f"Клиент: {resolution_ru} Use that interpretation for the earlier quotation, not a new value.",
        )
    elif style == 3:
        turns = (
            f"Клиент: {topic_ru} Автозаполнение уже предложило вариант, но я его пока не принимал.",
            "Поддержка: Предложение автозаполнения не считаем доказательством. Нужна буквальная запись и подтверждение назначения из исходника.",
            f"Клиент: Переписываю без исправлений: {value}. Пробелы вокруг ячейки были только отступом таблицы.",
            "Проверка: Копия обрезана, так что соседний заголовок мог относиться к другой колонке. Я сверяю расположение, не форму символов.",
            "Поддержка: Пока оставляем назначение неустановленным. После сверки уточните именно смысл уже приведенной записи, не присылая ее повторно.",
            f"Клиент: {resolution_ru} Теперь можно завершить перенос: подтверждение получено из полной формы, а не из автоподстановки.",
        )
    else:
        turns = (
            f"Customer: {topic_en} The preliminary field suggestion is unreliable because two source blocks were flattened together.",
            f"Поддержка: В выписке оставлено {value}. Не перевожу и не нормализую; сначала установим назначение записи.",
            "Customer: I found the full source. Please disregard the adjacent heading; it was attached to the wrong column during copying.",
            f"Проверка: {resolution_en} Это окончательное пояснение к приведенной выше ячейке; нового значения в этой реплике нет.",
        )
    return "\n".join(turns)


def pairs():
    """Yield exactly 500 deterministic (family, positive, contrast) triples."""
    for spec in _FAMILIES:
        (family, literals, positive_class, contrast_class, topic_ru, topic_en,
         positive_ru, positive_en, contrast_ru, contrast_en) = spec
        for literal in literals:
            positive_value = f"[[{positive_class}|{literal}]]"
            contrast_value = (
                f"[[{contrast_class}|{literal}]]" if contrast_class else literal
            )
            for style in range(5):
                yield (
                    family,
                    _thread(topic_ru, topic_en, positive_value, positive_ru, positive_en, style),
                    _thread(topic_ru, topic_en, contrast_value, contrast_ru, contrast_en, style),
                )


def _check():
    """Validate the contract without files, external packages, or randomness."""
    rows = list(pairs())
    assert rows == list(pairs()), "generation is not deterministic"
    assert len(rows) == 500
    counts = Counter(family for family, _, _ in rows)
    assert len(counts) == 20 and set(counts.values()) == {25}
    assert len({spec[0] for spec in _FAMILIES}) == 20
    specs = {spec[0]: spec for spec in _FAMILIES}
    markup = re.compile(r"\[\[([^\[\]|]+)\|([^\[\]|]+)\]\]")
    seen = set()
    turns = Counter()
    contrasts = Counter()
    for family, positive, contrast in rows:
        spec = specs[family]
        assert all(isinstance(part, str) for part in (family, positive, contrast))
        positive_marks = markup.findall(positive)
        assert len(positive_marks) == 1
        label, literal = positive_marks[0]
        assert label == spec[2] and literal in spec[1]
        expected = [(spec[3], literal)] if spec[3] else []
        assert markup.findall(contrast) == expected
        assert not spec[3] or spec[3] != label
        contrasts["different_class" if spec[3] else "non_entity"] += 1
        for text in (positive, contrast):
            assert text.count(literal) == 1
            clean = markup.sub(lambda match: match[2], text)
            assert not any(char in clean for char in "[]|")
            normalized = " ".join(clean.casefold().split())
            assert normalized not in seen, "duplicate text after normalization"
            seen.add(normalized)
            size = len(text.splitlines())
            assert 3 <= size <= 6
            turns[size] += 1
    assert len(seen) == 1000
    return counts, turns, contrasts


if __name__ == "__main__":
    families, turn_counts, contrast_counts = _check()
    print(f"pairs={sum(families.values())}; families={len(families)}; unique_texts=1000")
    print(f"pairs_per_family={dict(sorted(families.items()))}")
    print(f"turn_counts={dict(sorted(turn_counts.items()))}")
    print(f"contrast_counts={dict(sorted(contrast_counts.items()))}")
