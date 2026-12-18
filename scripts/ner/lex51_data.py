"""Generate and audit an offline, wholly synthetic Russian 51-label NER corpus."""

import argparse
import random
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

if __package__:
    from .lex_data import date_text, json_bytes, masked, normalize, sha256
else:
    from lex_data import date_text, json_bytes, masked, normalize, sha256


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "experiments/ner/lex51-data"
DEFAULT_SEED = 20261215
VERSION = "ru-lex51-v1"
SIZES = {"train": 12000, "arb_train": 960, "dev": 960, "transfer": 960}

CONTEXT = {
    "surname": "ФАМИЛИЯ", "name": "ИМЯ", "patron": "ОТЧЕСТВО",
    "birth": "ДАТА_РОЖДЕНИЯ", "origin": "МЕСТО_РОЖДЕНИЯ", "city": "ГОРОД",
    "street": "УЛИЦА", "unit": "ДОМ_КВАРТИРА", "country": "СТРАНА",
    "location": "МЕСТОПОЛОЖЕНИЕ", "issuer": "ПАСПОРТ_КЕМ_ВЫДАН",
    "org": "ОРГАНИЗАЦИЯ", "industry": "ОТРАСЛЬ", "job": "ДОЛЖНОСТЬ", "salary": "ЗАРПЛАТА",
}
STRUCTURED = {
    "login": "ЛОГИН", "password": "ПАРОЛЬ", "token": "ТОКЕН", "zip": "ИНДЕКС",
    "account": "СЧЕТ", "pan": "КАРТА_PAN", "cvv": "КАРТА_CVV", "pin": "КАРТА_PIN",
    "expiry": "КАРТА_СРОК", "bik": "БИК", "bank": "БАНК", "settlement": "РАСЧЕТНЫЙ_СЧЕТ",
    "corr": "КОРР_СЧЕТ", "iban": "IBAN", "swift": "SWIFT", "esp": "ЭСП",
    "vin": "VIN", "pts": "ПТС", "plate": "ГОСНОМЕР", "policy": "ОСАГО",
    "licseries": "ВУ_СЕРИЯ", "licnum": "ВУ_НОМЕР", "passseries": "ПАСПОРТ_СЕРИЯ",
    "passnum": "ПАСПОРТ_НОМЕР", "passdept": "ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ",
    "taxorg": "ИНН_ЮЛ", "taxperson": "ИНН_ФЛ", "ogrn": "ОГРН", "snils": "СНИЛС",
    "email": "EMAIL", "phone": "ТЕЛЕФОН", "ip": "IP", "mac": "MAC", "url": "URL",
    "cookie": "COOKIE", "geo": "ГЕОЛОКАЦИЯ",
}
FIELDS = CONTEXT | STRUCTURED
SLOT = re.compile(r"\{(~?)([a-z]+)(?::([a-z]+))?\}")

# Each family belongs to exactly one split. A tilde renders the same pool without
# a label. Repeated slots in a row share a surface, even when only one is labeled.
FAMILIES = {
    "train": {
        "handover": (
            "Утром ключ оставили у {name:gen} {patron:gen} {surname:gen}; конверт вернулся пустым.",
            "Передайте папку {name:dat} {patron:dat} {surname:dat}, а расписку положите в сейф.",
            "С {name:ins} {patron:ins} {surname:ins} очередь на выдачу уже согласована.",
            "На расписке три слова подряд: {surname} {name} {patron}. Подписи внизу пока нет.",
            "Пакет получит {name}, второй экземпляр оформлен на фамилию {surname}. Лист {~ref}.",
        ),
        "family_album": (
            "Под младенческой фотографией подпись: родился {birth}, место рождения — {origin}.",
            "На двух карточках одна дата, {~birth}: слева день съёмки, справа день рождения — {birth}.",
            "Из семейной хроники: {origin} — оттуда он родом; переехал, как только открылся порт. Лист {~ref}.",
            "Где появился на свет? Говорили, что это {origin}. Дата в анкете: {birth}.",
        ),
        "parcel_label": (
            "На посылку: {country}, {zip}, {city}, {street}, {unit}. Код заказа: {~zip}.",
            "Напечатайте на наклейке {city} / {street} / {unit}; индекс отдельно над штрихкодом: {zip}.",
            "Доставку отвязали от старого адреса. Теперь: {street}, {unit}, город {city}. Страна {country}.",
            "Вернули отправление {~ref}: в адресе было {unit}, а в поле индекса пропустили {zip}.",
        ),
        "facility_chat": (
            "Ищите стойку {location}; на планшете булавка стоит на {geo}, но вход с другой стороны.",
            "Я уже не у кассы. Где теперь? {location}. Для подъезда на машине скинули точку ({geo}).",
            "Координаты встречи: {geo}. Если навигатор врёт, ориентир такой: {location}. Смена {~ref}.",
        ),
        "employment_offer": (
            "В {org} берут на должность «{job}»: обещают {salary}, бонусы отдельно. Отрасль — {industry}.",
            "Пишу про вакансию: нужен {job}, работодатель {org}. Сферу обозначили как {industry}.",
            "Бюджет на мебель — {~salary}. Сотруднику столько же по договору: {salary}. Смета {~ref}.",
            "По окладу договорились на {salary}; название позиции оставили прежним, «{job}».",
        ),
        "passport_copy": (
            "Паспорт {passseries} {passnum}, выдан: {issuer}; код подразделения {passdept}.",
            "Орган, оформивший паспорт: «{issuer}». Серия {passseries} стоит до номера {passnum}.",
            "На скане под печатью {passdept} — именно код подразделения. Копию подшили как лист {~ref}.",
        ),
        "credentials_reset": (
            "Для входа учётка {login}, пароль «{password}». Токен приложения: {token}.",
            "После сброса {password} надо вводить при входе как пароль; прежний логин {login} остался.",
            "Вебхук принимает заголовок Authorization: Bearer {token}. Доступ в интерфейс по {email}.",
        ),
        "payment_terminal": (
            "Карта {pan} ({expiry}), на обороте CVC {cvv}. PIN: {pin}, счёт списания: {account}.",
            "В ячейке ПИН стоит {pin}; под ним срок до {expiry}. Номер карты: {pan}.",
            "Проверочный код с оборота — {cvv}. Такой же номер партии {~cvv} отношения к карте не имеет.",
            "Код с экрана {~pin} одноразовый, а PIN самой карты {pin}. Платёжная запись {~ref}.",
        ),
        "payment_order": (
            "Платёжное поручение\nБанк {bank}\nБИК {bik}\nР/с {settlement}\nК/с {corr}",
            "Получателю в {bank}: на расчётный {settlement}, корреспондентский {corr}, БИК {bik}.",
            "Реквизиты для перевода: БИК {bik}; {bank}. Счёт держателя {account}, не счёт фирмы {settlement}.",
        ),
        "international_payout": (
            "Валютный перевод вернулся: IBAN {iban}, SWIFT {swift}. Электронное средство платежа: {esp}.",
            "Сначала реквизит банка для зарубежного маршрута — {swift}; номер в поле IBAN: {iban}.",
            "Номер ЭСП получателя {esp}; это не идентификатор самой операции {~ref}.",
        ),
        "fleet_intake": (
            "Авто принято: ПТС {pts}, VIN {vin}, госномер {plate}, страховка ОСАГО {policy}.",
            "На кузове выбит {vin}. Табличку с номером {plate} пока не меняли; в базе ПТС {pts}.",
            "За рулём допущен сотрудник с ВУ {licseries} {licnum}; предъявлен полис ОСАГО {policy}.",
            "Серия водительского — {licseries}. Число {~licnum} вверху это код заявки, номер ВУ ниже: {licnum}.",
        ),
        "registry_import": (
            "Строка справочника: {org}; ИНН фирмы {taxorg}, ОГРН {ogrn}. Пропускать пустые строки.",
            "ИНН человека {taxperson}, СНИЛС {snils}. Служебный номер записи {~ref}.",
            "Не подставлять ИНН организации {taxorg} вместо личного ИНН {taxperson}; ОГРН {ogrn} не трогать.",
        ),
        "signature_block": (
            "На связи: {name} {surname}\nтел. {phone}\nпочта <{email}>\nстраница: {url}",
            "Ответ лучше на {email}. Если вложение не пройдёт, звоните {phone}; форму оставили на {url}.",
            "Письмо пришло с {email}, это же адрес для входа. Ник в соседнем сервисе — {login}.",
        ),
        "desk_network": (
            "После замены сетевой карты: IP {ip}, MAC {mac}. Страница диагностики {url}, cookie {cookie}.",
            "В журнале прокси осталась пара cookie «{cookie}»; источник запроса: {ip}.",
            "Наклейку считывай по MAC {mac}, а не по IP {ip}. Наряд под номером {~ref} закрыт.",
        ),
        "inventory_only": (
            "На полке {~zip} лежат папки версии {~cvv}; ячейка сборки {~ref}.",
            "Тираж запустили {~birth}; оформление стенда обошлось в {~salary}. Строка сметы {~ref}.",
            "В словаре макетов «{~name}» подписывает цвет краски; соседние образцы из партии {~ref}.",
            "{~licnum} — артикул пружины, {~ref} — количество в остатке по накладной.",
        ),
    },
    "arb_train": {
        "badge_call": (
            "— Чей бейдж снимаем с крючка?\n— {name:gen} {patron:gen} {surname:gen}. Нитку оставь.",
            "Ведущий переспросил: фамилия {surname}, а обращение на сцене {name} {patron}, верно?",
        ),
        "biography_card": (
            "Редактор биографии записал: «{origin}» в ответ на вопрос где родился, «{birth}» — когда.",
            "Вместо даты первого выезда {~birth} напечатать день рождения {birth}. Полоса {~ref}.",
        ),
        "subscription_envelope": (
            "Конверт подписного отдела: индекс {zip}; адрес подписчика {street}, {unit} ({city}, {country}).",
            "{country} оставили на клапане, а {city} и {street} с {unit} перенесли на лицевую часть. Индекс {zip}.",
        ),
        "site_guide": (
            "До строения пешком, дальше свернуть {location}; метка пункта спуска: {geo}.",
            "{geo} — отметка места на плане площадки, на местности ждут {location}.",
        ),
        "staff_survey": (
            "Ответы на опрос: «{org}» в графе работодателя; «{industry}» в графе рынка; позиция {job}, заработок {salary}.",
            "Заполнявший анкету работает как {job}. Доход по месту работы {org} — {salary}.",
        ),
        "identity_reconciliation": (
            "Сверили только две строки: орган выдачи {issuer}, шифр подразделения {passdept}. Паспорт: {passseries}/{passnum}.",
            "Для идентификации разделите {passseries} (серия) и {passnum} (номер паспорта); оформлен в {issuer}.",
        ),
        "proxy_export": (
            "Строка выгрузки браузера: {url} → {ip}; сетевой интерфейс {mac}; Cookie: {cookie}.",
            "Фрагмент истории соединений: {ip} на входе к {url}; прибор с MAC {mac} отдал {cookie} как cookie.",
        ),
        "auth_handoff": (
            "Завели доступ под именем {login}, пароль присвоен «{password}». Ключ для SDK отдельно: {token}.",
            "Введите имя пользователя {login}, ниже впишите пароль {password}; сессия продолжится с токеном {token}.",
        ),
        "checkout_dispute": (
            "Магазину указали только номер карты {pan} и месяц/год {expiry}; код с оборота {cvv} вводили в терминал.",
            "Снятие со счёта {account} отменено. {~pin} — код подтверждения, а персональный ПИН {pin} не менялся.",
        ),
        "invoice_questions": (
            "Для счёта поставщика берём {settlement}, банковская строка: {bank}, {bik}, корр. {corr}.",
            "Проверила счёт на оплату: {corr} указан как корреспондентский, {settlement} как расчётный, {bik} как БИК банка {bank}.",
        ),
        "clearing_messages": (
            "Запрос маршрута: IBAN получателя «{iban}», идентификатор банка SWIFT «{swift}». Номер ЭСП — {esp}.",
            "Канал ЭСП {esp} не задействован: клиринг выбрал {swift} и счёт {iban} в формате IBAN.",
        ),
        "inspection_record": (
            "Сверка на площадке: под стеклом VIN {vin}; гос. рег. знак {plate}; ОСАГО {policy}; паспорт машины {pts}.",
            "Водительское проверено по двум полям, по серии {licseries} и номеру {licnum}. VIN для акта {vin}.",
        ),
        "tax_support": (
            "Выбирали статус плательщика: у предприятия ИНН {taxorg} с ОГРН {ogrn}, у человека ИНН {taxperson} и СНИЛС {snils}.",
            "СНИЛС в личном обращении — {snils}. Поле ИНН физлица содержит {taxperson}; индекс запроса {~ref}.",
        ),
        "repair_callback": (
            "Мастер перезвонит по {phone}; результат испытаний можно послать на {email}.",
            "Квитанцию для обратной связи оставили с двумя строками:\n{email}\n{phone}",
        ),
        "aisle_restock": (
            "Нужны кассеты к принтеру: товар {~licnum}, количество {~ref}. Поставить под полку {~zip}.",
            "Печатали афишу {~birth}; смета на аренду щита {~salary}, согласование номер {~ref}.",
        ),
    },
    "dev": {
        "manuscript_ack": (
            "В благодарностях сначала фамилия {surname}, затем {name} и отчество {patron}. Сноску не переносите.",
            "Рукопись адресована {name:dat} {patron:dat} {surname:dat}; редактору ждут другой экземпляр.",
        ),
        "genealogy_register": (
            "Указатель родословной: родилась {birth}, населённый пункт рождения {origin}. Запись {~ref}.",
            "В левой колонке {~birth} — дата описи, в правой {birth} — дата появления на свет. Место: {origin}.",
        ),
        "water_notice": (
            "Уведомление об отключении воды по адресу {street}, {unit}, {city}, {country}; почтовый индекс {zip}.",
            "Рассылка ЖКХ включила один адрес: {city} ({zip}), {street}, {unit}; страна в профиле — {country}.",
        ),
        "survey_log": (
            "Бригада разворачивает штатив {location}. GPS на момент записи: {geo}. Замер {~ref}.",
            "Отметьте точку как {geo}; в полевом описании положение названо так: «{location}».",
        ),
        "labor_mediation": (
            "В споре фигурируют {org} и сотрудник в должности «{job}». Трудовой заработок {salary}; сфера — {industry}.",
            "Посреднику сообщили отрасль ({industry}) и ежемесячный заработок ({salary}); должность — {job}.",
        ),
        "border_clerk": (
            "В графу issuing authority перенесено {issuer}; номер паспорта {passnum}, серия {passseries}, код {passdept}.",
            "Инспектор сверяет в паспорте блок {passseries} {passnum}; в строке выдачи «{issuer}», шифр подразделения {passdept}.",
        ),
        "access_diary": (
            "Из дневника администратора: имя пользователя {login}; пароль, который пришлось задать, — {password}; ключ сессии {token}.",
            "Для SSO логин совпал с адресом ({email}), но в соседнем приложении вводят {login}. Пароль там «{password}».",
        ),
        "statement_annotation": (
            "На полях выписки подписано: {account} — счёт физлица, {pan} — карта к нему. Поля карты: {expiry} и CVV {cvv}.",
            "На наклейке {~pin} номер коробки; на полоске владельца {pin} подписан как ПИН карты. Запись {~ref}.",
        ),
        "bank_migration": (
            "После смены банка справочник хранит {bank} (БИК {bik}); привязка р/с {settlement}, счёт корреспондента {corr}.",
            "Ключ склейки при переносе: {bik}. Реквизиты после склейки: {corr} в поле к/с, {settlement} в поле р/с, банк {bank}.",
        ),
        "wallet_screen": (
            "Во вкладке международных зачислений: {swift} в строке BIC, {iban} в строке IBAN. По кошельку — номер ЭСП {esp}.",
            "На экране кошелька показывался ЭСП {esp}; для валютной операции вместо него указаны IBAN {iban} и SWIFT {swift}.",
        ),
        "tow_receipt": (
            "Акт эвакуации фиксирует регзнак {plate}, VIN {vin}, ПТС {pts}, сведения о полисе ОСАГО {policy}.",
            "Пропуск на штрафстоянку по водительскому: {licseries}/{licnum}. Государственный знак вывозимой машины — {plate}.",
        ),
        "pension_stub": (
            "В пенсионной выписке СНИЛС {snils}; личный ИНН {taxperson}. По страхователю: ИНН {taxorg}, ОГРН {ogrn}.",
            "У страхователя ИНН {taxorg} и регистрационный номер ОГРН {ogrn}; в колонку получателя перенесён СНИЛС {snils}.",
        ),
        "workshop_invite": (
            "На семинар запись по адресу {email} либо по телефону {phone}; ссылку на программу {url} оставили в конце.",
            "Телефон для вопросов {phone}, письмо с тезисами ждут на {email}. Форма отказа от приглашения: {url}.",
        ),
        "router_photograph": (
            "С фотографии роутера переписали MAC {mac}. IP с экрана {ip}, cookie браузера — {cookie}.",
            "У сетевого порта видна метка {mac} как аппаратный адрес; снимок диагностики показывает {ip} и cookie {cookie}.",
        ),
        "caption_proof": (
            "{~birth} в подписи — дата печати таблички, а {~name} — название узора. Номер тиража {~ref}.",
            "Эти шесть цифр {~passnum} — номер клише; {~cvv} — отметка толщины, лист {~ref}.",
        ),
    },
    "transfer": {
        "radio_rollcall": (
            "[эфир]\n— Пакет с пометкой для {name:gen} {patron:gen} {surname:gen}.\n— Принято, повтор не нужен.",
            "Говорит {name} {patron} {surname}, запишите на обороте. В эфир больше не выходим.",
            "— С кем вчера говорили? — С {name:ins} {patron:ins} {surname:ins}; шум стоял страшный.",
        ),
        "oral_testimony": (
            "«{origin}, вот где я появился на свет». После паузы назвал число рождения — {birth}.",
            "— Не когда крестили, а когда родились? — {birth}. — А где? — {origin}.\n[фрагмент {~ref}]",
        ),
        "address_rebus": (
            "С обратной стороны чека прочли адрес снизу вверх: {unit} ← {street} ← {city} ← {zip} ← {country}.",
            "«{country}» на первом сгибе, под ним {zip} и {city}; сбоку втиснули {street}, {unit}. Это адрес владельца.",
        ),
        "field_beacon": (
            "Маяк у нас {location}; зафиксировали долготу и широту в карточке точки: [{geo}].",
            "Вместо стрелки на стене передали словами: «{location}». С трекера получили пару {geo}.",
        ),
        "career_interview": (
            "«Как называлась ваша работа?» — «{job}, в {org}. За неё выходило {salary}».\nРед.: отрасль — {industry}.",
            "Вы спрашивали не про цены: {~salary} стоил стенд, а на должности {job} платили {salary}. Отрывок {~ref}.",
        ),
        "translated_stamp": (
            "Перевод штампа: [выдавший паспорт орган — {issuer}]. Выше был блок {passseries}·{passnum}; ниже код {passdept}.",
            "Сначала в перевод пойдёт номер {passnum}; не склеивать с серией {passseries}. Печать: {issuer}, подразделение {passdept}.",
        ),
        "kiosk_ocr": (
            "ВОЙТИ\n{login}\nПАРОЛЬ → {password}\nСЕССИОННЫЙ КЛЮЧ → {token}",
            "На выцветшем экране для входа уцелел логин {login}, ниже — {password} как пароль. Под строкой «Bearer» читается {token}.",
        ),
        "receipt_reverse": (
            "оборот\n{pan} / карта\n{expiry} / годна до\n{cvv} / код с оборота\n{account} / банковский счёт",
            "{~cvv} рядом с ценой относится к товару. Возле номера карты {pan} тот же код указан как CVC {cvv}.",
            "В протокол внесли ПИН карты {pin}, а число {~pin} на чеке обозначает номер кассовой смены. Лист {~ref}.",
        ),
        "legal_payment_excerpt": (
            "В приложении к иску приведены {corr} (корреспондентский) и {settlement} (расчётный); банк {bank}, его БИК {bik}.",
            "Цитата из заявления: «Поручение адресовали банку {bank}; код БИК {bik}, средства на {settlement}, к/с {corr}».",
        ),
        "remittance_margin": (
            "На полях валютного извещения три приписки: «{iban} это IBAN», «{swift} это SWIFT», «{esp} это ЭСП».",
            "Если платёж электронным средством, используйте его номер {esp}. Для банка указали {iban} (IBAN), затем {swift} (SWIFT).",
        ),
        "road_control_radio": (
            "Пост вызывает базу: регистрационный знак {plate}; по раме читаю VIN {vin}; ПТС {pts}; ОСАГО {policy}.",
            "Продиктовано двумя группами: {licseries}, затем {licnum}. Это серия и номер прав, а не табельный код {~ref}.",
        ),
        "audit_interrogation": (
            "— Чьи данные в журнале? — У фирмы ИНН {taxorg}, ОГРН {ogrn}; у подписанта личный ИНН {taxperson}, СНИЛС {snils}.",
            "Из протокола сверки: в ответ на вопрос о СНИЛС назван {snils}; о налоговом номере самого подписанта — {taxperson}.",
        ),
        "voice_mail": (
            "[автоответчик] Наберите меня по {phone}. Если поздно, отправьте ответ сюда: <{email}>. Страница {url}.",
            "[расшифровка] Для звонков оставили {phone}; для писем продиктовали {email}. Название темы не разобрали.",
        ),
        "network_postmortem": (
            "Снимок телеметрии: у интерфейса {mac} сменился IP на {ip}, но браузер сохранил cookie {cookie}.",
            "Инженер на разборе: «{ip} — адрес узла, {mac} — его аппаратный идентификатор. Вот пара cookie: {cookie}».",
        ),
        "rehearsal_transcript": (
            "[репетиция] Слово «{~name}» обозначает световой сигнал; {~birth} поставили как дату показа. Дубль {~ref}.",
            "[шорох] Шесть цифр {~passnum} на доске — код оттенка; {~pin} под ним — номер палитры. Кадр {~ref}.",
        ),
    },
}

# Invented roots, disjoint even before adding suffixes and case endings.
PEOPLE = (
    ("Аурелан Бериван Велимор Горонар Доремир Елистан",
     "Зорепрядов Глинозвонов Веретольев Медноплавцев Буревеснов Утросветов Ярнолётов",
     "Олежан Сятолар Любонар Миронар Радовен Веселан Стожар"),
    ("Желенар Иларвен Камелар Ладемин Мелорин Нерослав",
     "Сланцекрылов Зернодолов Голосветов Пенныежов Лунокрутов Рунодворов",
     "Златодар Летозар Камнелан Ясномир Листван Мягколан"),
    ("Оренал Перевир Радеван Севелир Таремир Устилан",
     "Порошлегов Кленоплавов Стеклояров Теплогнездов Шкивоградов Серебронитев",
     "Куполан Озеродар Мелкозар Зорелан Синесвет Тихоряд"),
    ("Фарелиан Хореван Цвеломир Чарелан Шелевир Эстелар",
     "Мховолунов Парусокрутов Чернилояров Граньлесов Ледовязов Звукобров",
     "Волнодар Заресвет Кремнелан Путезар Ивомир Речелан"),
)
PLACES = (
    "Жарнолесье Тинногривск Мернодольск Янтаровей Ветротесово Ружеплёс Сумеречный-Яр",
    "Щеброгорье Спицевышск Бисероречье Златовязь Льняноброды Рубежолуг",
    "Ракушьевалье Камнегнездье Бережнотень Коралоплеск Ладонолесск Звоногарь",
    "Чертоплесовье Флюгерополь Мерзлобережье Синегонск Холмоволок Фонароглядск",
)
COUNTRIES = (
    "Альвенор Берендал Велсар Горделия Думаир Естрелон",
    "Жемчура Ивения Кедраль Лумирак Мерсада Норделла",
    "Орминта Пеленор Рунделла Сольмерия Тавелар Ульвена",
    "Фалмир Хедорна Церувия Чарвена Шеллора Эрдония",
)
MOTIFS = (
    "Меднокрылый|Ржаной|Веретённый|Пихтовый|Искристый|Бархатный|Лунопрядный|Тальниковый",
    "Гранёный|Чешуйчатый|Звонкий|Пунцовый|Меловой|Рогозовый|Сычевый|Клиновидный",
    "Янтарный|Круглоскатный|Инейный|Стекловатный|Ладейный|Тростниковый|Утёсный|Бронзовый",
    "Гелиевый|Флюгерный|Вязовый|Струнный|Сумрачный|Лоскутный|Облачный|Звездочётный",
)
WORK = {
    "job": (
        "наладчик шепчущих прессов|оператор пылевых арф|мастер лунных оттисков|проектировщик сумеречных указателей|сборщик паровых рам",
        "ремонтник стеклянных румбов|диспетчер вьюжных мачт|специалист по настройке тростниковых датчиков|оператор звенящего ситца",
        "механик облачных колб|проверяющий туманных витрин|контролёр прессованных эхо-плит|сборщик ступенчатых линз",
        "смотритель громовых водосбросов|наладчик теневых резаков|мастер холодных зеркал|регулировщик поплавковых штор",
    ),
    "industry": (
        "производство паровых рам|калибровка светящихся шестерён|обработка ржаного текстолита|изготовление шумовых табличек",
        "выпуск вьюжных мачт|ткачество звонкого ситца|прокат теневых тележек|обжиг слюдяной резьбы",
        "сборка облачных колб|прессование эхо-плит|литография по туману|проектирование морских абажуров",
        "литьё холодных зеркал|выпуск громовых водосбросов|воздушная грузовая миниатюра|производство поплавковых штор",
    ),
}
CASES = {"nom": 0, "gen": 1, "dat": 2, "ins": 3}
ALNUM = "0123456789ABCDEFGHJKLMNPRSTUVWXYZ"


def make_person(rng, part):
    roots = PEOPLE[part]
    name, surname, patron = (rng.choice(pool.split()) for pool in roots)
    female = rng.choice((False, True))
    return {
        "name": tuple(name + suffix for suffix in (("а", "ы", "е", "ой") if female else ("", "а", "у", "ом"))),
        "surname": tuple(surname + suffix for suffix in (("а", "ой", "ой", "ой") if female else ("", "а", "у", "ым"))),
        "patron": tuple(patron + suffix for suffix in (("овна", "овны", "овне", "овной") if female else ("ович", "овича", "овичу", "овичем"))),
    }


def grouped(rng, digits, widths, separators=("", " ", "-")):
    cuts = (0, *widths, len(digits))
    return rng.choice(separators).join(digits[a:b] for a, b in zip(cuts, cuts[1:]))


def numeric_value(rng, field):
    def digits(n):
        return f"{rng.randrange(10**n):0{n}d}"

    def letters(n, alphabet=ALNUM):
        return "".join(rng.choices(alphabet, k=n))

    if field == "birth":
        day = date(1947, 1, 1) + timedelta(days=rng.randrange(365 * 60))
        return date_text(rng, day), day.isoformat()
    if field == "unit":
        house, floor, room = rng.randint(1, 399), rng.randint(1, 12), rng.randint(1, 299)
        surface = rng.choice((f"д. {house}, корп. {floor}, кв. {room}",
                              f"дом {house}/{floor}, квартира {room}", f"д.{house} к.{floor} кв.{room}"))
        return surface, f"{house}/{floor}/{room}"
    if field == "salary":
        rubles = 100 * rng.randint(280, 2840)
        amount = rng.choice((str(rubles), f"{rubles:,}".replace(",", " "), f"{rubles:,}".replace(",", "\u202f")))
        return amount + rng.choice((" ₽/мес.", " руб. в месяц", " рублей ежемесячно")), str(rubles)
    if field in {"login", "password", "token", "cookie", "email", "url"}:
        slug = letters(rng.randint(7, 12), "abcdefghjkmnpqrstuvwxyz23456789")
        if field == "login":
            value = rng.choice((f"maket_{slug}", f"dummy.{slug}", f"{slug}-proba"))
        elif field == "password":
            value = rng.choice((f"!maket-{slug}#", f"dummy_{slug}!7", f"{slug}*PROBA?"))
        elif field == "token":
            value = rng.choice((f"not_a_key_{slug}", f"mock.{slug}.invalid", f"sample-token:{slug}"))
        elif field == "cookie":
            value = rng.choice((f"mock_session={slug}", f"trial_id={slug}", f"sandbox.sid={slug}"))
        elif field == "email":
            value = rng.choice((f"{slug}@mail.invalid", f"mail+{slug}@example.test", f"box.{slug}@example.invalid"))
        else:
            value = rng.choice((f"https://guide.invalid/{slug}", f"http://{slug}.example.test/forma",
                                f"https://panel.invalid/otvet?id={slug}"))
        return value, slug
    if field == "expiry":
        month, year = rng.randint(1, 12), rng.randint(2023, 2042)
        return rng.choice((f"{month:02}/{year % 100:02}", f"{month:02}/{year}", f"{month:02}.{year % 100:02}")), f"{year:04}-{month:02}"
    if field == "pan":
        length = rng.choice((13, 15, 16, 16, 19))
        body = "0" + digits(length - 2)
        total = sum((2 * int(c) - 9 if int(c) > 4 else 2 * int(c)) if i % 2 == 0 else int(c)
                    for i, c in enumerate(reversed(body)))
        value = body + str((-total + rng.randint(1, 9)) % 10)  # deliberately fails Luhn
        return grouped(rng, value, range(4, length, 4)), value
    if field in {"account", "settlement", "corr"}:
        prefix = {"account": "00817", "settlement": "00702", "corr": "00101"}[field]
        value = prefix + digits(15)  # impossible account-balance prefix
        return grouped(rng, value, (5, 8, 9, 13), ("", "", " ")), value
    if field == "iban":
        value = "ZZ00" + letters(rng.choice((11, 16, 18, 20, 24)))
        return grouped(rng, value, range(4, len(value), 4), ("", " ")), value
    if field == "swift":
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        value = letters(4, alphabet) + "ZZ" + letters(2)
        if rng.choice((False, True)):
            value += letters(3)
        return value, value
    if field == "esp":
        value = "000" + digits(10)
        return grouped(rng, value, (3,), ("-", " ")), value
    if field == "vin":
        value = "000" + letters(8) + digits(6)  # unassigned WMI
        return value, value
    if field == "pts":
        if rng.choice((False, True)):
            value = "00" + letters(2, "ЫЩЪЬЭ") + digits(6)
            return grouped(rng, value, (2, 4), ("", " ")), value
        value = "000" + digits(12)
        return value, value
    if field == "plate":
        value = letters(1, "АВЕКМНОРСТУХ") + digits(3) + letters(2, "АВЕКМНОРСТУХ") + rng.choice(("00", "000"))
        return grouped(rng, value, (6,), (" ", "")), value
    if field == "policy":
        value = letters(3, "ЫЩЪЬЭ") + digits(10)
        return grouped(rng, value, (3,), (" ", "-", "")), value
    if field == "passdept":
        value = "00" + digits(4)
        return grouped(rng, value, (3,), ("-", "-", "")), value
    if field in {"licseries", "passseries"}:
        suffix = letters(2, "АВЕКМНОРСТУХ") if field == "licseries" and rng.choice((False, True)) else digits(2)
        value = "00" + suffix
        return grouped(rng, value, (2,), (" ", "", " ")), value
    if field in {"taxorg", "taxperson", "ogrn", "snils"}:
        width = {"taxorg": 10, "taxperson": 12, "ogrn": 13, "snils": 11}[field]
        body = "00" + digits(width - 3)
        if field == "taxorg":
            valid = sum(int(c) * w for c, w in zip(body, (2, 4, 10, 3, 5, 9, 4, 6, 8))) % 11 % 10
        elif field == "taxperson":
            valid = sum(int(c) * w for c, w in zip(body, (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8))) % 11 % 10
        elif field == "ogrn":
            valid = int(body) % 11 % 10
        else:
            control = sum(int(c) * w for c, w in zip(body[:9], range(9, 0, -1))) % 101 % 100
            valid = control % 10
        value = body + str((valid + rng.randint(1, 9)) % 10)
        if field == "snils":
            surface = rng.choice((value, f"{value[:3]}-{value[3:6]}-{value[6:9]} {value[9:]}"))
            return surface, value
        return value, value
    if field == "phone":
        # Reserved fictional subscriber range, or non-routable Russian area code.
        if rng.choice((False, True)):
            area, last = rng.choice(("202", "303", "415", "617", "718", "808")), "01" + digits(2)
            return rng.choice((f"+1 ({area}) 555-{last}", f"+1-{area}-555-{last}", f"+1{area}555{last}")), f"1{area}555{last}"
        n = digits(7)
        return rng.choice((f"+7 (000) {n[:3]}-{n[3:5]}-{n[5:]}", f"+7 000 {n}", f"+7000{n}")), f"7000{n}"
    if field == "ip":
        if rng.choice((False, True)):
            prefix = rng.choice(("192.0.2", "198.51.100", "203.0.113"))
            value = f"{prefix}.{rng.randint(1, 254)}"
            return value, value
        tail = f"{rng.getrandbits(16):x}:{rng.getrandbits(16):x}"
        return f"2001:db8::{tail}", f"2001:db8::{tail}"
    if field == "mac":
        value = "02" + f"{rng.getrandbits(40):010x}"  # locally administered, unicast
        surface = grouped(rng, value, range(2, 12, 2), (":", "-"))
        return rng.choice((surface, surface.upper())), value
    if field == "geo":
        lat, lon = rng.randint(-5549999, -5500000) / 100000, rng.randint(-13999999, -13950000) / 100000
        return rng.choice((f"{lat:.5f}, {lon:.5f}", f"{lat:.5f}; {lon:.5f}",
                           f"{-lat:.5f}° ю. ш., {-lon:.5f}° з. д.")), f"{lat:.5f}/{lon:.5f}"
    if field in {"zip", "bik"}:
        value = "00" + digits(4 if field == "zip" else 7)
        return value, value
    value = digits({"cvv": 3, "pin": 4, "licnum": 6, "passnum": 6, "ref": 6}[field])
    return value, value


def value_for(rng, part, field):
    if field in WORK:
        value = rng.choice(WORK[field][part].split("|"))
        return value, normalize(value)
    if field in {"origin", "city", "location", "issuer", "country", "street", "bank", "org"}:
        place = rng.choice(PLACES[part].split())
        motif = rng.choice(MOTIFS[part].split("|"))
        if field == "country":
            value = rng.choice(COUNTRIES[part].split())
            return rng.choice((value, f"Республика {value}")), normalize(value)
        if field in {"origin", "city", "location", "issuer"}:
            formats = {
                "origin": ("село {p}", "посёлок {p}", "{p}", "деревня {p}"),
                "city": ("г. {p}", "{p}", "город {p}"),
                "location": ("у северного павильона станции {p}", "у въезда в {p}",
                             "за навесом остановки {p}", "на платформе станции {p}"),
                "issuer": ("отделом паспортной службы округа {p}", "службой удостоверений города {p}",
                           "паспортным бюро управления округа {p}"),
            }[field]
            return rng.choice(formats).format(p=place), normalize(place)
        head, noun = {
            "street": (("пер.", "переулок", "бульвар", "ул.", "улица"), ("Поворот", "Тупик", "Вал", "Ряд")),
            "bank": (("КБ", "банк", "АО Банк"), ("Регистр", "Клёп", "Накат", "Раструб")),
            "org": (("ООО", "АО", "артель", "бюро", "фонд"), ("Балансир", "Фонарь", "Серпантин", "Вымпел")),
        }[field]
        name = f"{motif} {rng.choice(noun)}"
        if field == "street":
            # Use grammatical street-type and name combinations.
            prefix = rng.choice(head[:3])
            if rng.randrange(3) == 0:
                prefix = rng.choice(head[3:])
                return f"{prefix} {motif[:-2]}ая", normalize(motif)
            return f"{prefix} {name}", normalize(name)
        return f"{rng.choice(head)} «{name}»", normalize(name)
    # Hash the canonical value, not its rendering or the row seed. Small
    # domains are disjoint at the full-value level without split-coded digits.
    for _ in range(1000):
        surface, canonical = numeric_value(rng, field)
        if int(sha256(f"lex51-pool-v1:{canonical}".encode())[:8], 16) % len(SIZES) == part:
            return surface, canonical
    raise ValueError(f"Could not sample {field} in partition {part}")


def label_inventory():
    docs = ROOT / "extracted/docs/classes.md"
    labels = re.findall(r"^\|[^|]*\(`([^`]+)`\)[^|]*\|", docs.read_text(encoding="utf-8"), re.M)
    if (len(labels) != 51 or len(set(labels)) != 51 or set(labels) != set(FIELDS.values())
            or len(CONTEXT) != 15 or len(STRUCTURED) != 36):
        raise ValueError("Generator labels do not match extracted/docs/classes.md")
    return labels


def render(rng, part, template):
    person = make_person(rng, part)
    cache, spans, evidence, decoys = {}, [], [], []
    text, cursor = "", 0
    for match in SLOT.finditer(template):
        unlabeled, field, case = match.groups()
        case = case or "nom"
        key = (field, case)
        if key not in cache:
            if field in person:
                forms = person[field]
                cache[key] = forms[CASES[case]], normalize(forms[0])
            else:
                if case != "nom":
                    raise ValueError(f"Case on non-name slot {field}")
                cache[key] = value_for(rng, part, field)
        surface, canonical = cache[key]
        text += template[cursor:match.start()]
        span = {"start": len(text), "end": len(text) + len(surface)}
        if unlabeled:
            decoys.append((field, span, surface, canonical))
        else:
            spans.append({**span, "type": FIELDS[field]})
            evidence.append((field, surface, canonical, field in person and case != "nom"))
        text += surface
        cursor = match.end()
    return text + template[cursor:], spans, evidence, decoys


def generate(seed, split, part):
    rng = random.Random(f"{seed}:{split}:render")
    families = FAMILIES[split]
    positives, negatives = [], []
    for family, patterns in families.items():
        polarity = {any(not m[1] for m in SLOT.finditer(pattern)) for pattern in patterns}
        if len(polarity) != 1:
            raise ValueError(f"Mixed polarity in {family}")
        (positives if True in polarity else negatives).append(family)
    plans = {False: positives, True: negatives}
    seen, uses, polarity_uses = set(), Counter(), Counter()
    for i in range(SIZES[split]):
        negative = i % 8 == 7
        plan = plans[negative]
        family = plan[polarity_uses[negative] % len(plan)]
        polarity_uses[negative] += 1
        patterns = families[family]
        variant = uses[family] % len(patterns)
        uses[family] += 1
        template = patterns[variant]
        for _ in range(1000):
            text, spans, evidence, decoys = render(rng, part, template)
            if normalize(text) not in seen:
                break
        else:
            raise ValueError(f"Exhausted independent surfaces in {split}/{family}/{variant}")
        seen.add(normalize(text))
        row = {"id": f"lex51-{split}-{i:05d}", "split": split, "language": "ru", "text": text,
               "entities": spans, "family_id": family, "source": "synthetic", "generator_version": VERSION}
        yield row, evidence, decoys, normalize(SLOT.sub(" ZZSLOTZZ ", template))


def build(out, seed):
    labels = label_inventory()
    manifest = {
        "version": VERSION, "seed": seed, "language": "ru", "labels": labels,
        "source": "Independently authored Russian templates and invented placeholder pools; no corpus rows or network. "
                  "extracted/docs/classes.md is used only to verify the label inventory.",
        "label_groups": {"context": list(CONTEXT.values()), "structured": list(STRUCTURED.values())},
        "offsets": "Zero-based, end-exclusive Python Unicode code points; exact slot slices, all ordered and non-overlapping.",
        "annotation": "Hand-labeled template slots, no rule output used. Labels cover selected subspans of composite "
                      "fields, excluding surrounding syntax. A look-alike can be left untagged even when an identical "
                      "value elsewhere in the same row is annotated. Unlabeled slots can also form negative rows.",
        "placeholder_policy": "No sourced identities or secrets. Fictional people, places, institutions, and job profiles; "
                              "reserved example network space/domains, non-routable or reserved fictional phone numbers, "
                              "mock secrets, and deliberately unissued prefixes or invalid checksums where applicable.",
        "partitioning": "One split per authored family. Disjoint lexicon roots or fixed hash of canonical value, "
                        "independent of surface format and CLI seed. Decoys use the same split's pools. "
                        "Shared topics and realistic format conventions are intentional, not shared templates.",
        "small_domains": {
            "КАРТА_СРОК": "Full month/year pairs are disjoint; the 12 months and 20 years (2023–2042) are shared "
                         "components, so full values repeat inside each split.",
            "ДАТА_РОЖДЕНИЯ": "Full calendar dates are disjoint; day, month names, and years can recur across splits.",
            "КАРТА_CVV": "1,000 possible three-digit strings, partitioned by full value; repeats within splits are expected.",
            "КАРТА_PIN": "10,000 possible four-digit strings, partitioned by full value.",
            "Other": "Individual digits, series or routing prefixes, currency units, house/room components, common "
                     "word fragments, and split-independent syntax can recur. Isolated short numbers are not secrets "
                     "and can match values in the wild by chance.",
        },
        "normalization": "NFKC, casefold, ё→е, non-alphanumeric token separators collapsed. Canonical keys compare "
                         "format variants using base values (e.g., date ISO, expiry YYYY-MM, raw identifier, or name lemma).",
        "masking": "Compare normalized text, entity-only masks (with digit runs masked), and full untyped template "
                   "masks including all decoys. Cross-split value overlap checks include unlabeled slots.",
        "splits": {}, "overlap_counts": {},
    }
    keys, values, canonical = {}, {}, {}
    payloads = {}
    for part, split in enumerate(SIZES):
        keys[split] = defaultdict(set)
        values[split], canonical[split] = defaultdict(set), defaultdict(set)
        rows, stats, support, families = [], Counter(), Counter(), Counter()
        for row, evidence, decoys, full_mask in generate(seed, split, part):
            text, spans = row["text"], row["entities"]
            if len(spans) != len(evidence) or not text or "{" in text or "}" in text:
                raise ValueError(f"Invalid rendering: {row}")
            slot_spans = [(field, span, surface, semantic) for span, (field, surface, semantic, _) in zip(spans, evidence)]
            last_end = 0
            for field, span, surface, semantic in sorted(slot_spans + decoys, key=lambda x: x[1]["start"]):
                start, end = span["start"], span["end"]
                if not (last_end <= start < end <= len(text) and text[start:end] == surface == surface.strip()):
                    raise ValueError(f"Invalid or overlapping offsets in {row}")
                last_end = end
                if "type" in span and span["type"] != FIELDS[field]:
                    raise ValueError(f"Invalid label in {row}")
                values[split][field].add(normalize(surface))
                canonical[split][field].add(semantic)
            if spans != sorted(spans, key=lambda x: x["start"]):
                raise ValueError(f"Unordered spans in {row}")
            support.update(span["type"] for span in spans)
            families[row["family_id"]] += 1
            stats["negatives"] += not spans
            stats["context_documents"] += any(item[0] in CONTEXT for item in evidence)
            stats["structured_documents"] += any(item[0] in STRUCTURED for item in evidence)
            stats["inflected_name_documents"] += any(item[3] for item in evidence)
            gold_values = {(field, surface) for field, surface, _, _ in evidence}
            stats["same_surface_gold_and_decoy_documents"] += any((field, surface) in gold_values
                                                                  for field, _, surface, _ in decoys)
            keys[split]["normalized_texts"].add(normalize(text))
            keys[split]["entity_masked_templates"].add(masked(text, spans))
            keys[split]["all_slot_masked_templates"].add(full_mask)
            keys[split]["family_ids"].add(row["family_id"])
            rows.append(row)

        if (len(rows) != SIZES[split] or len(rows) != len(keys[split]["normalized_texts"])
                or set(support) != set(labels) or not stats["negatives"] or not stats["inflected_name_documents"]
                or not stats["same_surface_gold_and_decoy_documents"] or set(families) != set(FAMILIES[split])):
            raise ValueError(f"Incomplete coverage or duplicated rows in {split}")
        random.Random(f"{seed}:{split}:shuffle").shuffle(rows)
        filename = f"{split}.jsonl"
        payloads[filename] = b"".join(map(json_bytes, rows))
        manifest["splits"][split] = {
            "file": filename, "sha256": sha256(payloads[filename]), "documents": len(rows), **stats,
            "entities": sum(support.values()), "label_support": support, "family_documents": families,
            "max_chars": max(len(row["text"]) for row in rows),
            "unique_keys": {kind: len(items) for kind, items in keys[split].items()},
            "unique_normalized_values_by_class": {label: len(values[split][field]) for field, label in FIELDS.items()},
            "unique_canonical_values_by_class": {label: len(canonical[split][field]) for field, label in FIELDS.items()},
        }

    for left, right in combinations(SIZES, 2):
        pair = {kind: len(items & keys[right][kind]) for kind, items in keys[left].items()}
        for kind, pools in (("normalized", values), ("canonical", canonical)):
            pair[f"{kind}_values_by_class"] = {
                label: len(pools[left][field] & pools[right][field]) for field, label in FIELDS.items()
            }
            pair[f"{kind}_values_any_class_including_decoys"] = len(
                set().union(*pools[left].values()) & set().union(*pools[right].values())
            )
        if any(any(value.values()) if isinstance(value, dict) else value for value in pair.values()):
            raise ValueError(f"Cross-split overlap in {left}/{right}: {pair}")
        manifest["overlap_counts"][f"{left}/{right}"] = pair

    out.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (out / name).write_bytes(payload)
    (out / "manifest.json").write_bytes(json_bytes(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    manifest = build(args.out, args.seed)
    for split, info in manifest["splits"].items():
        print(f"{split}: {info['documents']} rows, {info['negatives']} negatives, {info['entities']} spans, "
              f"{len(info['label_support'])} labels, {len(info['family_documents'])} families, "
              f"{info['same_surface_gold_and_decoy_documents']} same-surface gold/decoy rows")
    print(f"Verified offsets and zero checked overlaps for all split pairs. Manifest: {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
