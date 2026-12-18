"""Independent, deterministic synthetic NER control; no model or corpus inputs."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("extracted/docs/classes.md", "experiments/ner/dual-v3/schema.json")
OUTPUT = ROOT / "experiments/ner/ml_scraber/none-test"

# Each row has a type, a value format, and three independently worded contexts
# per language. Braces mark the entire entity, not its surrounding field label.
# Numeric identifiers intentionally use invalid/zero authorities, not real IDs.
CASES = [
    ("ФАМИЛИЯ", "Небывалов{n}",
     "Фамилия вымышленного заявителя: {}.|В макете фамилию заменили на {}.|В графе фамилии персонажа стоит {}.",
     "The fictional applicant's surname is {}.|Use {} as the character's last name.|The mock surname field contains {}."),
    ("ИМЯ", "Небыван{n}",
     "Имя персонажа: {}.|В анкете вымышленного участника указано имя {}.|Обращайтесь к герою по имени {}.",
     "The character's given name is {}.|Enter {} in the fictional first-name field.|The imaginary participant goes by {}."),
    ("ОТЧЕСТВО", "Небыванович{n}",
     "Отчество персонажа: {}.|В макете анкеты отчество записано как {}.|Для вымышленного заявителя выбрано отчество {}.",
     "The fictional patronymic is {}.|Put {} in the mock patronymic field.|The character's patronymic was changed to {}."),
    ("ДАТА_РОЖДЕНИЯ", "0{n}.02.1800",
     "Дата рождения вымышленного героя: {}.|В макете герой родился {}.|Поле даты рождения персонажа содержит {}.",
     "The fictional character was born on {}.|The mock date of birth is {}.|Record {} as the imaginary applicant's birth date."),
    ("МЕСТО_РОЖДЕНИЯ", "Небывалоград-{n}",
     "Место рождения героя: {}.|Вымышленный заявитель родился в городе {}.|В поле места рождения вписали {}.",
     "The character's birthplace is {}.|The fictional applicant was born in {}.|Use {} for the mock place of birth."),
    ("ЛОГИН", "fixture_user_{n}",
     "Логин несуществующей учётной записи: {}.|Для входа в макет указан логин {}.|Поле имени пользователя содержит {}.",
     "The nonexistent account's login is {}.|Use {} as the mock sign-in username.|The username field contains {}."),
    ("ПАРОЛЬ", "NOT-A-REAL-PASSWORD!{n}",
     "Нерабочий пароль макета: {}.|В поле пароля фиктивной записи стоит {}.|Для демонстрации пароль заменён на {}.",
     "The unusable mock password is {}.|The fictional account's password field reads {}.|Replace the demo password with {}."),
    ("ТОКЕН", "NOT-A-VALID-TOKEN-{n}",
     "Нерабочий ключ API: {}.|Поле токена доступа в макете содержит {}.|Вместо секретного токена используется {}.",
     "The deliberately unusable API key is {}.|The mock access token is {}.|The demo bearer token has the value {}."),
    ("ГОРОД", "Небывалоград-{n}",
     "Город в вымышленном адресе: {}.|В адресной форме выбран город {}.|Доставку в макете направили в город {}.",
     "The fictional address has city {}.|Choose {} in the mock address city field.|The delivery address lists {} as its city."),
    ("УЛИЦА", "улица Небывалая-{n}",
     "Улица в макете адреса: {}.|В вымышленном адресе указана {}.|Для адресного поля улицы выбрана {}.",
     "The fictional street address uses {}.|The mock street field contains {}.|Use {} as the street in the demo address."),
    ("ДОМ_КВАРТИРА", "д. 0{n}, кв. 0{n}",
     "Дом и квартира в макете: {}.|В вымышленном адресе номер дома и квартиры записан как {}.|Адресное поле помещения содержит {}.",
     "The mock house and apartment field is {}.|The fictional address gives building and flat as {}.|Use {} for the demo house and apartment."),
    ("ИНДЕКС", "00000{n}",
     "Почтовый индекс вымышленного адреса: {}.|В адресной форме индекс заменили на {}.|Макет конверта содержит почтовый индекс {}.",
     "The fictional postal code is {}.|The mock mailing address uses postcode {}.|The demo envelope's ZIP field contains {}."),
    ("СТРАНА", "Небывалия-{n}",
     "Страна в вымышленном адресе: {}.|Гражданство персонажа: {}.|В поле страны выбрано вымышленное государство {}.",
     "The fictional address lists country {}.|The character's citizenship is {}.|Select the imaginary country {} in the country field."),
    ("МЕСТОПОЛОЖЕНИЕ", "Небывалая область-{n}",
     "Вымышленный регион проживания: {}.|В поле региона адреса указана {}.|Местоположение персонажа описано как {}.",
     "The fictional residence region is {}.|The mock address region is {}.|The character's location is given as {}."),
    ("СЧЕТ", "0000000000000000000{n}",
     "Личный банковский счёт персонажа: {}.|Номер счёта физлица в макете равен {}.|В поле личного банковского счёта стоит {}.",
     "The character's personal bank account is {}.|The mock individual's account number is {}.|Use {} in the personal bank account field."),
    ("КАРТА_PAN", "0000 0000 0000 000{n}",
     "Номер несуществующей карты: {}.|Поле PAN в макете содержит {}.|На вымышленной платёжной карте напечатано {}.",
     "The nonexistent card number is {}.|The mock PAN field contains {}.|The fictional payment card displays {}."),
    ("КАРТА_CVV", "00{n}",
     "CVV несуществующей карты: {}.|В макете поле CVC2 заполнено значением {}.|Код проверки фиктивной карты указан как {}.",
     "The nonexistent card's CVV is {}.|The mock CVC2 field reads {}.|The fictional card verification code is {}."),
    ("КАРТА_PIN", "000{n}",
     "PIN несуществующей карты: {}.|В макете карточный ПИН равен {}.|ПИН-код фиктивной банковской карты заменён на {}.",
     "The nonexistent card's PIN is {}.|The mock bank card PIN field contains {}.|The fictional payment card uses PIN {}."),
    ("КАРТА_СРОК", "0{n}/00",
     "Срок действия несуществующей карты: {}.|В макете карты поле окончания действия равно {}.|На фиктивной карте срок указан как {}.",
     "The nonexistent card expires on {}.|The mock card's expiry field reads {}.|The fictional payment card has expiration {}."),
    ("БИК", "00000000{n}",
     "БИК несуществующего банка: {}.|В макете банковских реквизитов БИК равен {}.|Поле российского БИК содержит {}.",
     "The fictional bank's Russian BIK is {}.|The mock domestic bank identifier is {}.|The Russian BIK field contains {}."),
    ("БАНК", "Банк Небывалый-{n}",
     "Название вымышленного банка: {}.|В банковской форме получателем выбран {}.|Фиктивная кредитная организация называется {}.",
     "The fictional bank is called {}.|The mock bank-name field contains {}.|The imaginary credit institution is {}."),
    ("РАСЧЕТНЫЙ_СЧЕТ", "0000000000000000010{n}",
     "Расчётный счёт вымышленной организации: {}.|В реквизитах макета расчётный счёт равен {}.|Поле расчётного счёта компании содержит {}.",
     "The fictional company's settlement account is {}.|The mock business current account reads {}.|Use {} for the organization's settlement account."),
    ("КОРР_СЧЕТ", "0000000000000000020{n}",
     "Корреспондентский счёт вымышленного банка: {}.|В макете реквизитов корсчёт равен {}.|Поле корреспондентского счёта содержит {}.",
     "The fictional bank's correspondent account is {}.|The mock correspondent account field reads {}.|Use {} as the demo bank's correspondent account."),
    ("IBAN", "ZZ00 0000 0000 0000 0000 0{n}",
     "Заведомо невалидный IBAN: {}.|В макете международный счёт IBAN записан как {}.|Поле IBAN содержит фиктивное значение {}.",
     "The deliberately invalid IBAN is {}.|The mock international account's IBAN reads {}.|Use {} in the fictional IBAN field."),
    ("SWIFT", "ZZZZZZ0{n}XXX",
     "Невалидный SWIFT вымышленного банка: {}.|В макете поле SWIFT/BIC содержит {}.|Международный код фиктивного банка указан как {}.",
     "The fictional bank's invalid SWIFT code is {}.|The mock SWIFT/BIC field contains {}.|Use {} as the demo international bank identifier."),
    ("ЭСП", "000-000000000{n}",
     "Номер фиктивного электронного средства платежа: {}.|В макете кошелька номер ЭСП равен {}.|Поле номера электронного средства платежа содержит {}.",
     "The fictional electronic payment instrument number is {}.|The mock e-wallet instrument is numbered {}.|Use {} as the demo electronic payment instrument number."),
    ("VIN", "0000000000000000{n}",
     "Невалидный VIN макетного автомобиля: {}.|В поле VIN вымышленной машины вписано {}.|Идентификатор транспортного средства в макете: {}.",
     "The model vehicle's invalid VIN is {}.|The fictional car's VIN field contains {}.|Use {} as the demo vehicle identification number."),
    ("ПТС", "00 ТТ 00000{n}",
     "Серия и номер фиктивного ПТС: {}.|В макете паспорта транспортного средства указан номер {}.|Поле бумажного ПТС заполнено значением {}.",
     "The fictional Russian vehicle passport number is {}.|The mock PTS series and number read {}.|Use {} for the paper vehicle passport field."),
    ("ГОСНОМЕР", "А00{n}АА 00",
     "Невалидный госномер макетной машины: {}.|Регистрационный знак вымышленного автомобиля: {}.|В поле госномера машины указан {}.",
     "The model car's invalid registration plate is {}.|The fictional vehicle's license plate reads {}.|Use {} in the mock car registration plate field."),
    ("ОСАГО", "ТЕСТ-000000000{n}",
     "Номер несуществующего полиса ОСАГО: {}.|В макете автострахования полис ОСАГО указан как {}.|Поле ОСАГО содержит невалидную серию и номер {}.",
     "The nonexistent OSAGO policy number is {}.|The mock compulsory motor insurance policy reads {}.|Use {} for the invalid demo OSAGO series and number."),
    ("ВУ_СЕРИЯ", "00 0{n}",
     "Серия фиктивного водительского удостоверения: {}.|В макете ВУ поле серии равно {}.|Серия водительских прав персонажа записана как {}.",
     "The fictional driving licence series is {}.|The mock driver's licence series field reads {}.|Use {} as the demo Russian driving licence series."),
    ("ВУ_НОМЕР", "00000{n}",
     "Номер фиктивного водительского удостоверения: {}.|В макете ВУ номер равен {}.|Поле номера водительских прав содержит {}.",
     "The fictional driving licence number is {}.|The mock driver's licence number field reads {}.|Use {} as the demo driving permit number."),
    ("ПАСПОРТ_СЕРИЯ", "00 0{n}",
     "Серия фиктивного внутреннего паспорта РФ: {}.|В макете российского паспорта серия равна {}.|Поле серии внутреннего паспорта содержит {}.",
     "The fictional Russian internal passport series is {}.|The mock domestic passport's series reads {}.|Use {} in the Russian internal passport series field."),
    ("ПАСПОРТ_НОМЕР", "00000{n}",
     "Номер фиктивного внутреннего паспорта РФ: {}.|В макете российского паспорта номер равен {}.|Поле номера внутреннего паспорта содержит {}.",
     "The fictional Russian internal passport number is {}.|The mock domestic passport number reads {}.|Use {} in the Russian internal passport number field."),
    ("ПАСПОРТ_КЕМ_ВЫДАН", "НЕСУЩЕСТВУЮЩИМ ОТДЕЛОМ МАКЕТОВ-{n}",
     "Кем выдан фиктивный паспорт: {}.|В макете паспорта орган выдачи указан как {}.|Поле органа выдачи паспорта заполнено: {}.",
     "The fictional passport was issued by {}.|The mock passport's issuing authority is {}.|The passport issuer field contains {}."),
    ("ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ", "000-00{n}",
     "Код подразделения фиктивного паспорта: {}.|В макете паспорта код органа выдачи равен {}.|Поле кода паспортного подразделения содержит {}.",
     "The fictional passport's issuing department code is {}.|The mock passport subdivision code reads {}.|Use {} for the passport issuer's department code."),
    ("ОРГАНИЗАЦИЯ", "ООО «Небывалая Компания-{n}»",
     "Вымышленная организация называется {}.|Название юридического лица в макете: {}.|Контрагентом в демонстрации выступает {}.",
     "The fictional legal entity is called {}.|The mock organization name is {}.|The imaginary contractor is {}."),
    ("ОТРАСЛЬ", "разработка несуществующих симуляторов-{n}",
     "Отрасль вымышленной компании: {}.|Сфера деятельности организации в макете: {}.|Для фиктивного предприятия указана отрасль {}.",
     "The fictional company's industry is {}.|The mock organization's business sector is {}.|The imaginary enterprise operates in {}."),
    ("ИНН_ЮЛ", "000000000{n}",
     "ИНН вымышленного юридического лица: {}.|В макете компании поле ИНН равно {}.|Налоговый номер фиктивной организации указан как {}.",
     "The fictional Russian legal entity's INN is {}.|The mock company's Russian tax number reads {}.|Use {} for the organization's INN field."),
    ("ИНН_ФЛ", "00000000000{n}",
     "ИНН вымышленного физического лица: {}.|В макете личной анкеты ИНН равен {}.|Налоговый номер персонажа указан как {}.",
     "The fictional individual's Russian INN is {}.|The mock person's Russian tax number reads {}.|Use {} in the individual's INN field."),
    ("ОГРН", "000000000000{n}",
     "ОГРН вымышленной организации: {}.|В макете реестра юридических лиц ОГРН равен {}.|Регистрационный номер фиктивной компании: {}.",
     "The fictional company's OGRN is {}.|The mock legal entity's state registration number is {}.|Use {} as the demo organization's OGRN."),
    ("СНИЛС", "000-000-000 0{n}",
     "СНИЛС вымышленного участника: {}.|В макете личной анкеты СНИЛС равен {}.|Номер страхового лицевого счёта персонажа: {}.",
     "The fictional participant's SNILS is {}.|The mock personal insurance account number is {}.|Use {} in the character's SNILS field."),
    ("ДОЛЖНОСТЬ", "испытатель вымышленных механизмов-{n}",
     "Должность персонажа: {}.|В макете сотрудник работает как {}.|Поле должности вымышленного работника содержит {}.",
     "The fictional employee's job title is {}.|The character works as {}.|The mock staff record lists the position {}."),
    ("ЗАРПЛАТА", "{n} условных единиц в месяц",
     "Зарплата вымышленного сотрудника: {}.|В макете ежемесячный оклад персонажа составляет {}.|Поле оплаты труда героя заполнено: {}.",
     "The fictional employee's salary is {}.|The mock character earns {}.|The imaginary worker's pay field reads {}."),
    ("EMAIL", "fixture{n}@example.invalid",
     "Почта несуществующего пользователя: {}.|В макете контактный email равен {}.|Поле электронной почты содержит {}.",
     "The nonexistent user's email is {}.|The mock contact email reads {}.|The email address field contains {}."),
    ("ТЕЛЕФОН", "+1 202 555 010{n}",
     "Зарезервированный вымышленный телефон: {}.|В макете контактный номер телефона равен {}.|Поле телефона персонажа содержит {}.",
     "The reserved fictional telephone number is {}.|The mock contact phone is {}.|The character's phone field contains {}."),
    ("IP", "192.0.2.{n}",
     "Документационный IP устройства: {}.|В макете сетевой адрес узла равен {}.|Поле IPv4 тестового устройства содержит {}.",
     "The documentation-only device IP is {}.|The mock host's network address is {}.|The demo device's IPv4 field contains {}."),
    ("MAC", "02:00:00:00:00:0{n}",
     "Локально назначенный MAC фиктивного интерфейса: {}.|В макете аппаратный адрес сетевой карты равен {}.|Поле MAC виртуального адаптера содержит {}.",
     "The fictional interface's locally administered MAC is {}.|The mock network adapter's hardware address is {}.|The virtual adapter MAC field contains {}."),
    ("URL", "https://example.invalid/probe/{n}",
     "Адрес несуществующей страницы: {}.|В макете ссылка на профиль ведёт на {}.|Поле URL содержит зарезервированный адрес {}.",
     "The nonexistent page's URL is {}.|The mock profile link points to {}.|The URL field contains the reserved address {}."),
    ("COOKIE", "fixture_session=NOT-A-SESSION-{n}",
     "Нерабочая cookie идентификации сессии: {}.|В макете сессионная cookie записана как {}.|Значение идентифицирующей cookie заменено парой {}.",
     "The unusable session identification cookie is {}.|The mock session cookie reads {}.|The identifying cookie pair is {}."),
    ("ГЕОЛОКАЦИЯ", "0.00000{n}, 0.00000{n}",
     "Фиктивные координаты персонажа в океане: {}.|В макете геопозиция задана парой {}.|Поле геолокации содержит условные координаты {}.",
     "The character's fictional offshore coordinates are {}.|The mock geolocation is the pair {}.|The location field contains the synthetic coordinates {}."),
    ("MIDDLE_NAME", "Небыванмид{n}",
     "Дополнительное имя персонажа, не отчество: {}.|В поле middle name вымышленной анкеты стоит {}.|Второе самостоятельное имя героя: {}.",
     "The fictional person's middle name is {}.|The mock additional given name, not a patronymic, is {}.|The separate middle-name field contains {}."),
    ("ЗАГРАНПАСПОРТ", "00 000000{n}",
     "Номер фиктивного загранпаспорта РФ: {}.|В макете российского заграничного паспорта стоит {}.|Поле загранпаспорта персонажа содержит {}.",
     "The fictional Russian international passport number is {}.|The mock Russian foreign-travel passport reads {}.|Use {} in the Russian international passport field."),
    ("ИНОСТРАННЫЙ_ПАСПОРТ", "VOID-FOREIGN-PASSPORT-{n}",
     "Номер паспорта вымышленного иностранного государства: {}.|В макете иностранный паспорт имеет номер {}.|Поле номера паспорта другой страны содержит {}.",
     "The fictional foreign country's passport number is {}.|The mock non-Russian passport is numbered {}.|Use {} for the imaginary foreign passport number."),
    ("ИНОСТРАННЫЙ_НАЛОГОВЫЙ_ID", "VOID-FOREIGN-TAX-{n}",
     "Личный налоговый ID вымышленной другой страны: {}.|В макете иностранный налоговый номер физлица равен {}.|Не российский ИНН, а зарубежный налоговый ID персонажа: {}.",
     "The fictional person's foreign tax ID is {}.|The mock non-Russian personal tax identifier is {}.|Use {} as the imaginary foreign taxpayer's ID."),
    ("ПОЛИС_ОМС", "000000000000000{n}",
     "Номер фиктивного полиса ОМС: {}.|В макете обязательного медицинского страхования номер полиса равен {}.|Поле полиса ОМС персонажа содержит {}.",
     "The fictional Russian compulsory health insurance policy number is {}.|The mock OMS policy reads {}.|Use {} as the character's mandatory medical insurance policy number."),
    ("СВИДЕТЕЛЬСТВО_О_РОЖДЕНИИ", "ТЕСТ-00 00000{n}",
     "Серия и номер фиктивного свидетельства о рождении: {}.|В макете свидетельство о рождении обозначено {}.|Поле свидетельства о рождении персонажа содержит {}.",
     "The fictional birth certificate series and number are {}.|The mock birth certificate reads {}.|Use {} in the character's birth certificate field."),
    ("СТС", "00 00 00000{n}",
     "Серия и номер фиктивного СТС: {}.|В макете свидетельства о регистрации автомобиля указан номер {}.|Поле СТС вымышленной машины содержит {}.",
     "The fictional vehicle registration certificate number is {}.|The mock STS series and number read {}.|Use {} for the car registration certificate, not the vehicle passport."),
    ("ID_КЛИЕНТА", "fixture-person-client-{n}",
     "ID вымышленного клиента-физлица: {}.|В макете клиентская карточка человека имеет идентификатор {}.|Поле идентификатора конкретного клиента содержит {}.",
     "The fictional individual customer's ID is {}.|The mock person's client record is identified by {}.|Use {} as the individual client identifier."),
    ("ВОЗРАСТ", "{n}0 лет",
     "Возраст вымышленного героя: {}.|В макете персонажу исполнилось {}.|Поле возраста участника заполнено: {}.",
     "The fictional character's stated age is {}.|The mock participant is aged {}.|The person's age field reads {}."),
    ("ЗДОРОВЬЕ", "синдром вымышленного свечения-{n}",
     "Диагноз вымышленного пациента: {}.|В макете у персонажа диагностирован {}.|Медицинская карточка героя содержит диагноз {}.",
     "The fictional patient's diagnosis is {}.|The mock character has been diagnosed with {}.|The imaginary person's health record states {}."),
    ("РАСОВАЯ_ПРИНАДЛЕЖНОСТЬ", "вымышленная раса Люмен-{n}",
     "Расовая принадлежность персонажа прямо указана: {}.|В макете герой относит себя к расе с названием {}.|Поле расовой принадлежности героя содержит {}.",
     "The character's explicitly stated race is {}.|The fictional person identifies their race as {}.|The mock person's racial identity field reads {}."),
    ("ЭТНИЧЕСКАЯ_ПРИНАДЛЕЖНОСТЬ", "вымышленный этнос Небывалы-{n}",
     "Этническая принадлежность героя: {}.|Персонаж прямо указал свой этнос: {}.|В макете анкеты этническая самоидентификация: {}.",
     "The character's explicitly stated ethnicity is {}.|The fictional person identifies ethnically as {}.|The mock person's ethnic identity field reads {}."),
    ("ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ", "поддержка вымышленного движения Небывал-{n}",
     "Политические взгляды героя: {}.|Персонаж прямо описал свои политические взгляды: {}.|В макете политическая позиция человека записана как {}.",
     "The character's stated political views are {}.|The fictional person explicitly describes their politics as {}.|The mock person's political beliefs field reads {}."),
    ("РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ", "вера в вымышленного Люмена-{n}",
     "Религиозные убеждения персонажа: {}.|Герой прямо назвал свою религиозную веру: {}.|В макете религиозная позиция человека записана как {}.",
     "The character's stated religious belief is {}.|The fictional person explicitly professes {}.|The mock person's religious beliefs field reads {}."),
    ("ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ", "вымышленный люменизм-{n}",
     "Философские убеждения героя: {}.|Персонаж прямо назвал свою философию: {}.|В макете философская позиция человека записана как {}.",
     "The character's stated philosophical belief is {}.|The fictional person explicitly follows the philosophy {}.|The mock person's philosophical convictions field reads {}."),
    ("ИНТИМНАЯ_ЖИЗНЬ", "состоит в вымышленном интимном союзе-{n}",
     "О своей интимной жизни герой прямо сообщил: {}.|В макете персонаж описал свою интимную жизнь: {}.|Явное утверждение об интимной жизни героя: {}.",
     "The fictional person explicitly states about their intimate life: {}.|The character directly describes their intimate life as follows: {}.|The mock record explicitly says of the person's intimate life: {}."),
    ("БИОМЕТРИЧЕСКИЙ_ОБРАЗЕЦ", "NOT-A-BIOMETRIC-TEMPLATE-{n}",
     "Нерабочий биометрический шаблон для установления личности: {}.|Для идентификации героя в макете используется значение биометрического шаблона {}.|Поле биометрического образца для распознавания личности содержит {}.",
     "The unusable biometric template for identity matching is {}.|The mock system identifies the person using biometric template value {}.|The biometric sample used to establish identity contains {}."),
    ("КПП_ЮЛ", "00000000{n}",
     "КПП в открытых реквизитах вымышленного юрлица: {}.|В макете публичных реквизитов организации КПП равен {}.|Поле КПП юридического лица в открытой карточке содержит {}.",
     "The fictional legal entity's public KPP is {}.|The mock company's published tax registration reason code is {}.|Use {} as the legal entity's KPP in public bank details."),
    ("ОГРНИП", "00000000000000{n}",
     "ОГРНИП в открытой карточке вымышленного ИП: {}.|В макете реестра предпринимателей ОГРНИП равен {}.|Публичный регистрационный номер фиктивного ИП: {}.",
     "The fictional sole proprietor's public OGRNIP is {}.|The mock sole trader's state registration number is {}.|Use {} as the OGRNIP in the imaginary entrepreneur's public record."),
]

# Paired RU/EN hard negatives. These are assertions about non-personal uses,
# unfilled fields, or explicitly out-of-scope concepts, not redacted positives.
NEGATIVES = [
    ("Дата выпуска макета: 03.02.1800; это не дата рождения.", "The mock edition was released on 03.02.1800; this is not a birth date."),
    ("Возраст здания составляет 60 лет.", "The building is 60 years old."),
    ("Возраст персонажа не указан и не вычисляется.", "The character's age is not stated and is not inferred."),
    ("Версия движка: 192.0.2; это не сетевой адрес.", "Engine version: 192.0.2; this is not a network address."),
    ("Размеры коробки: 10:20:30, без сетевого интерфейса.", "Box dimensions: 10:20:30, with no network interface involved."),
    ("Номер заказа: 000001, не идентификатор клиента.", "Order number: 000001, not a client identifier."),
    ("Артикул товара: fixture-person-client-0, не клиентская карточка.", "Product SKU: fixture-person-client-0, not a customer record."),
    ("UUID сборки: 00000000-0000-0000-0000-000000000000.", "Build UUID: 00000000-0000-0000-0000-000000000000."),
    ("Одноразовый SMS-код подтверждения: 0000; это не PIN карты.", "One-time SMS confirmation code: 0000; this is not a card PIN."),
    ("Код ошибки 001 не является CVV.", "Error code 001 is not a CVV."),
    ("Номер страницы 000001 не является паспортным номером.", "Page number 000001 is not a passport number."),
    ("Индекс массива равен 000001, адреса здесь нет.", "The array index is 000001; no postal address is given."),
    ("Счёт в игре: 0:0, банковских реквизитов нет.", "The game's score is 0:0; no bank details are present."),
    ("Стоимость оборудования: 6 условных единиц, не зарплата.", "Equipment cost: 6 fictional units, not a salary."),
    ("Бюджет проекта равен 3 условным единицам в месяц.", "The project budget is 3 fictional units per month."),
    ("Срок хранения образца: 06/00; это не карта.", "Sample retention label: 06/00; no payment card is involved."),
    ("Глава учебника называется «Политические взгляды».", "The textbook chapter is titled Political Views."),
    ("Статья обсуждает религиозные убеждения без сведений о людях.", "The article discusses religious beliefs without describing any person."),
    ("Курс посвящён философским убеждениям как общей теме.", "The course covers philosophical beliefs as a general subject."),
    ("В оглавлении есть раздел «Интимная жизнь».", "The table of contents includes a section titled Intimate Life."),
    ("Справочник болезней не содержит диагнозов пациентов.", "The disease handbook contains no patient diagnoses."),
    ("Лекция про этническую принадлежность не описывает участников.", "The lecture on ethnicity does not describe any attendee."),
    ("Заголовок таблицы: расовая принадлежность; строки пусты.", "Table heading: racial identity; all rows are empty."),
    ("Фотография лица обсуждается, но биометрический шаблон не приведён.", "A face photograph is discussed, but no biometric template is provided."),
    ("Голос звучал тихо; образца для идентификации здесь нет.", "The voice was quiet; no identity-matching sample is present."),
    ("ДНК упомянута как тема урока, а не значение шаблона.", "DNA is mentioned as a lesson topic, not a template value."),
    ("ID биометрической записи: fixture-bio-row-0; это не сам образец.", "Biometric record ID: fixture-bio-row-0; this is not the sample itself."),
    ("Отпечатки пальцев не снимались.", "No fingerprints were collected."),
    ("Наличие болезни у героя лишь предположили, диагноз не указан.", "Illness was only speculated about; no diagnosis is stated."),
    ("Убеждения человека неизвестны; не делайте выводов по одежде.", "The person's beliefs are unknown; do not infer them from clothing."),
    ("Имя поля: EMAIL; значение отсутствует.", "Field name: EMAIL; no value is supplied."),
    ("Поле телефона оставлено пустым.", "The phone field was left blank."),
    ("Пароль не задан.", "No password has been set."),
    ("Ключ доступа удалён без указания значения.", "The access key was removed without showing its value."),
    ("Cookie-технология обсуждается без пары имени и значения.", "Cookie technology is discussed without a name-value pair."),
    ("Cookie theme=dark меняет оформление и не идентифицирует сессию.", "The cookie theme=dark changes appearance and does not identify a session."),
    ("Токен лексера называется PLUS, это не ключ доступа.", "The lexer token is named PLUS; it is not an access key."),
    ("Логин как email разрешён, но сам адрес не указан.", "Email-based login is allowed, but no address is given."),
    ("Таблица требует URL, однако поле ссылки пусто.", "The table requires a URL, but the link field is empty."),
    ("Номер версии: 0000000000000001, не карта и не счёт.", "Version number: 0000000000000001, neither a card nor an account."),
    ("Маска адреса почты: <локальная часть> AT <домен>.", "Email mask: <local part> AT <domain>."),
    ("Числа 0.000001 и 0.000002 обозначают погрешности, не координаты.", "The numbers 0.000001 and 0.000002 are errors, not coordinates."),
    ("Паспорт изделия не является паспортом человека.", "A product specification passport is not a person's passport."),
    ("Серия книги: 00 01; документ удостоверения личности не обсуждается.", "Book series: 00 01; no identity document is involved."),
    ("Банка для краски пуста; кредитных организаций здесь нет.", "The paint can is empty; no banking institution is mentioned."),
    ("Улица как тип адресного поля описана без названия.", "Street is described as an address field type without a name."),
    ("Дом нарисован на схеме без номера и адреса.", "A house is drawn on the diagram without a number or address."),
    ("Должность в штатном шаблоне пока не заполнена.", "The position in the staffing template has not been filled in."),
    ("Фраза «налоговый идентификатор» дана без номера и владельца.", "The phrase tax identifier is given without a number or owner."),
    ("Номера ПТС, СТС, ОСАГО и ОМС в макете отсутствуют.", "The mock form provides no vehicle passport, registration, motor policy or health policy numbers."),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(records, schema, expected):
    ids, texts, counts, languages, families = set(), set(), Counter(), Counter(), set()
    positives = negatives = 0
    for row, specification in zip(records, expected, strict=True):
        require(set(row) == {"text", "id", "family_id", "entities"}, "Invalid record keys")
        text, identifier, family = row["text"], row["id"], row["family_id"]
        require(isinstance(text, str) and text.strip(), "Empty text")
        require(isinstance(identifier, str) and identifier not in ids, "Duplicate ID")
        normalized = " ".join(text.casefold().split())
        require(normalized not in texts, "Duplicate normalized text")
        require(isinstance(family, str) and family, "Invalid family ID")
        ids.add(identifier)
        texts.add(normalized)
        families.add(family)
        language, kind, value = specification
        languages[language] += 1
        entities = row["entities"]
        require(isinstance(entities, list), "Invalid entities container")
        require(len(entities) == (0 if kind is None else 1), "Wrong entity count")
        previous_end = 0
        for entity in entities:
            require(set(entity) == {"start", "end", "type"}, "Invalid entity keys")
            start, end = entity["start"], entity["end"]
            require(type(start) is int and type(end) is int, "Noninteger offset")
            require(previous_end <= start < end <= len(text), "Invalid or overlapping bounds")
            require(entity["type"] in schema and entity["type"] == kind, "Unknown or wrong type")
            require(text[start:end] == value, "Span does not match intended surface")
            require(text.count(value) == 1, "Ambiguous surface occurrence")
            previous_end = end
            counts[kind] += 1
        positives += bool(entities)
        negatives += not entities
    require(len(records) == 520 and positives == 420 and negatives == 100, "Wrong totals")
    require(set(counts) == set(schema) and all(count == 6 for count in counts.values()), "Wrong coverage")
    require(languages == {"ru": 260, "en": 260}, "Wrong language balance")
    return {
        "records": len(records), "positive_records": positives, "negative_records": negatives,
        "entities": sum(counts.values()), "types": len(counts), "families": len(families),
        "records_by_language": dict(languages), "examples_per_type_min": min(counts.values()),
        "examples_per_type_max": max(counts.values()), "unique_ids": len(ids),
        "unique_normalized_texts": len(texts), "span_errors": 0,
    }


def main():
    source_bytes = {name: (ROOT / name).read_bytes() for name in SOURCES}
    schema = json.loads(source_bytes[SOURCES[1]])
    official = set(re.findall(r"\(`([^`]+)`\)", source_bytes[SOURCES[0]].decode("utf-8")))
    require(len(schema) == 70, "Expected exactly 70 schema types")
    require(len(official) == 51, "Expected exactly 51 documented types")
    require(official == {kind for kind, info in schema.items() if info["official"]}, "Official types disagree")
    require(len(CASES) == len({row[0] for row in CASES}) == 70, "Duplicate or missing case types")
    require({row[0] for row in CASES} == set(schema), "Case/schema mismatch")
    require(len(NEGATIVES) == 50, "Expected 50 bilingual negative pairs")
    records, expected = [], []
    for index, (kind, value_format, ru, en) in enumerate(CASES, 1):
        for language, contexts in (("ru", ru), ("en", en)):
            templates = contexts.split("|")
            require(len(templates) == 3, "Expected three contexts per language")
            for variant, template in enumerate(templates, 1):
                require(template.count("{}") == 1, "Expected exactly one entity slot")
                number = variant if language == "ru" else variant + 3
                value = value_format.format(n=number)
                # Translate natural-language entity values as well as contexts.
                if language == "en":
                    translations = {
                        "ВОЗРАСТ": f"{number}0 years",
                        "ЗАРПЛАТА": f"{number} fictional units per month",
                        "ДОЛЖНОСТЬ": f"tester of imaginary mechanisms-{number}",
                        "ОТРАСЛЬ": f"development of imaginary simulators-{number}",
                        "ЗДОРОВЬЕ": f"fictional luminescence syndrome-{number}",
                        "РАСОВАЯ_ПРИНАДЛЕЖНОСТЬ": f"imaginary Lumen race-{number}",
                        "ЭТНИЧЕСКАЯ_ПРИНАДЛЕЖНОСТЬ": f"imaginary Nebyval ethnicity-{number}",
                        "ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ": f"support for the imaginary Nebyval movement-{number}",
                        "РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ": f"belief in the imaginary Lumen-{number}",
                        "ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ": f"imaginary Lumenism-{number}",
                        "ИНТИМНАЯ_ЖИЗНЬ": f"is in an imaginary intimate partnership-{number}",
                    }
                    value = translations.get(kind, value)
                prefix, suffix = template.split("{}")
                records.append({
                    "text": prefix + value + suffix,
                    "id": f"none-probe-pos-{index:02d}-{language}-{variant}",
                    "family_id": f"none-probe-type-{index:02d}",
                    "entities": [{"start": len(prefix), "end": len(prefix) + len(value), "type": kind}],
                })
                expected.append((language, kind, value))
    for index, pair in enumerate(NEGATIVES, 1):
        for language, text in zip(("ru", "en"), pair, strict=True):
            records.append({"text": text, "id": f"none-probe-neg-{index:02d}-{language}",
                            "family_id": f"none-probe-negative-{index:02d}", "entities": []})
            expected.append((language, None, None))
    totals = validate(records, schema, expected)
    serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
    # Validate exactly the serialized representation that will be written, without
    # opening any preexisting outputs or additional source material.
    require(validate([json.loads(line) for line in serialized.splitlines()], schema, expected) == totals,
            "Serialization validation failed")
    manifest = {
        "name": "independent-none-probe", "version": 1,
        "purpose": "Additional synthetic control, not training data or a real-world benchmark",
        "independent_of": ["training corpora", "predictions", "other generation scripts"],
        "sources": [{"path": name, "sha256": hashlib.sha256(data).hexdigest()}
                    for name, data in source_bytes.items()],
        "output": {"path": str((OUTPUT / "probe.jsonl").relative_to(ROOT)),
                   "sha256": hashlib.sha256(serialized).hexdigest()},
        "offsets": "Zero-based Python Unicode code points; end exclusive; no normalization",
        "totals": totals,
        "type_status_counts": {"official": len(official), "extension": len(schema) - len(official)},
        "type_inventory": [{"type": kind, "status": "official" if info["official"] else "extension",
                            "category": info["category"], "examples": 6,
                            "examples_by_language": {"ru": 3, "en": 3},
                            **({"rule": info["rule"]} if "rule" in info else {})}
                           for kind, info in schema.items()],
        "safety": {
            "all_values_synthetic": True, "real_people_or_credentials_used": False,
            "standards_reserved": [".invalid domains", "192.0.2.0/24 documentation IPv4",
                                   "+1 202 555 0100-0199 fictional telephone range"],
            "deliberately_invalid": ["zero-authority financial and document IDs",
                                     "ZZ country code in IBAN and SWIFT", "zero VIN manufacturer code",
                                     "TEST/VOID/NOT-A identifiers and credentials"],
            "synthetic_not_globally_reserved": ["locally administered MACs (not globally unique)",
                                               "fictional names, organizations and beliefs",
                                               "offshore coordinates and invented diagnoses",
                                               "short card codes and dates (may coincide by chance)"],
            "note": "No registry or service was queried; format-invalid controls deliberately trade realism for safety.",
        },
        "families": "Six positive variants share one type family; each RU/EN negative pair shares one family. Keep families together when splitting.",
        "negative_design": "50 curated bilingual pairs: contextual numeric lookalikes, missing fields, non-personal topics, uncertainty, technical homonyms, non-identifying cookies and biometric record IDs.",
        "validation": {"passed": True, "checks": ["exact record and entity keys", "unique IDs",
                       "unique casefolded whitespace-normalized texts", "known types", "integer bounds",
                       "nonempty exact surface spans", "no overlaps", "one occurrence per surface",
                       "70-type coverage", "six examples per type", "RU/EN balance",
                       "100 empty-entity negatives", "serialized JSONL round trip"]},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "probe.jsonl").write_bytes(serialized)
    (OUTPUT / "probe-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**totals, **manifest["type_status_counts"]}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
