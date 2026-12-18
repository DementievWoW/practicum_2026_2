"""Blind, manually selected templates for the extra Balanced review.

Each template comes from text-only reading of every document in its
anonymized group; substitutions preserve Unicode offsets and do not read gold.
"""
SPECS = {
"G00": "Vendor: {ОРГАНИЗАЦИЯ}. Industry: {ОТРАСЛЬ}. Company tax ID {ИНН_ЮЛ}. ОГРН {ОГРН}.",
"G01": "Use {ЛОГИН} to sign in. The password is {ПАРОЛЬ}. API token: {ТОКЕН}",
"G02": "International transfer SWIFT {SWIFT} IBAN {IBAN} Electronic payment instrument number {ЭСП}",
"G03": "Письмо на {EMAIL} не дошло, вот телефон {ТЕЛЕФОН}.",
"G04": "Обратная связь Почта: {EMAIL} Телефон: {ТЕЛЕФОН}",
"G05": "Адрес не менялся — {ГОРОД}, {УЛИЦА}, {ДОМ_КВАРТИРА}. Звонок работает.",
"G06": "Это не адрес. Место рождения — {МЕСТО_РОЖДЕНИЯ}, дата рождения {ДАТА_РОЖДЕНИЯ}. Страна проживания сейчас {СТРАНА}.",
"G07": "Сверил международный перевод. IBAN {IBAN}, SWIFT {SWIFT}. Номер ЭСП клиента {ЭСП}.",
"G08": "Получатель не менялся. Банк {БАНК}, БИК {БИК}. Корсчёт {КОРР_СЧЕТ}, личный счёт {СЧЕТ}.",
"G09": "IBAN {IBAN} не исправляли. В карточке SWIFT {SWIFT}. Отдельно вписали номер кошелька ЭСП {ЭСП}.",
"G10": "Адрес не забудь: регион {МЕСТОПОЛОЖЕНИЕ}, индекс {ИНДЕКС}. Координаты входа {ГЕОЛОКАЦИЯ}.",
"G11": "Russian internal passport {ПАСПОРТ_СЕРИЯ} {ПАСПОРТ_НОМЕР}. Issued by {ПАСПОРТ_КЕМ_ВЫДАН}. Division code {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}.",
"G12": "Пароль {ПАРОЛЬ} пока не меняли. Логин {ЛОГИН}. Ключ доступа для обмена {ТОКЕН}.",
"G13": "Browser log Source IP: {IP} MAC: {MAC} GET {URL} Cookie: {COOKIE}",
"G14": "Позвоните по номеру {ТЕЛЕФОН} или пришлите копию на {EMAIL}.",
"G15": "Получатель {ОРГАНИЗАЦИЯ}, расчётный счёт {РАСЧЕТНЫЙ_СЧЕТ}. Вопросы по договору принимает {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}.",
"G16": "Номер ПТС {ПТС} не изменился. VIN {VIN}. Новый госномер {ГОСНОМЕР}, полис ОСАГО {ОСАГО}.",
"G17": "Счёт для расчётов {ОРГАНИЗАЦИЯ} не менялся: {РАСЧЕТНЫЙ_СЧЕТ}. Выписку попросил сотрудник {ФАМИЛИЯ} {ИМЯ} {ОТЧЕСТВО}.",
"G18": "Открывал {URL} с IP {IP}. В журнале cookie {COOKIE}. MAC устройства {MAC}.",
"G19": "Карточка доступа Учётная запись {ЛОГИН} Пароль {ПАРОЛЬ} Bearer {ТОКЕН}",
"G20": "Она не возражает. Должность {ДОЛЖНОСТЬ}, зарплата {ЗАРПЛАТА}. ИНН физлица {ИНН_ФЛ}. СНИЛС {СНИЛС}.",
"G21": "Отвезите заказ сюда: {ГОРОД}, {УЛИЦА}, {ДОМ_КВАРТИРА}. Буду до пяти.",
"G22": "Номер электронного средства платежа {ЭСП}. Реквизиты для перевода: SWIFT {SWIFT}, IBAN {IBAN}.",
"G23": "Личный счёт {СЧЕТ} открыт в {БАНК}. БИК {БИК}, к/с {КОРР_СЧЕТ}.",
"G24": "Please call {ТЕЛЕФОН}. Send a copy to {EMAIL} as well.",
"G25": "Паспорт {ПАСПОРТ_СЕРИЯ} № {ПАСПОРТ_НОМЕР} выдан {ПАСПОРТ_КЕМ_ВЫДАН}. Код подразделения {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}.",
"G26": "From the visitor book: {ФАМИЛИЯ}, {ИМЯ} {ОТЧЕСТВО}. He left early.",
"G27": "В штате он {ДОЛЖНОСТЬ}, оклад {ЗАРПЛАТА}. Личный ИНН {ИНН_ФЛ}, СНИЛС {СНИЛС}.",
"G28": "Внизу страницы стоит подпись: {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}.",
"G29": "Кадры ИНН сотрудника {ИНН_ФЛ} СНИЛС {СНИЛС} Должность {ДОЛЖНОСТЬ} Оклад {ЗАРПЛАТА}",
"G30": "Mailing address: {ДОМ_КВАРТИРА}, {УЛИЦА}, {ГОРОД}.",
"G31": "Индекс для писем {ИНДЕКС}. Регион: {МЕСТОПОЛОЖЕНИЕ}. Место выдачи на карте — {ГЕОЛОКАЦИЯ}.",
"G32": "Vehicle file VIN {VIN} Plate {ГОСНОМЕР} Vehicle title (ПТС) {ПТС} OSAGO {ОСАГО}",
"G33": "В заявлении указал дату рождения {ДАТА_РОЖДЕНИЯ} и место рождения {МЕСТО_РОЖДЕНИЯ}. Гражданство — {СТРАНА}.",
"G34": "Transfer to {ОРГАНИЗАЦИЯ}, corporate settlement account {РАСЧЕТНЫЙ_СЧЕТ}. For payment queries email {EMAIL}.",
"G35": "Номер карты {КАРТА_PAN}, срок {КАРТА_СРОК}. На обороте CVV {КАРТА_CVV}. PIN для карты {КАРТА_PIN}.",
"G36": "Проверили страницу {URL}. Клиент с адресом {IP}. Аппаратный адрес {MAC}. Пара cookie {COOKIE}.",
"G37": "Из анкеты для обмена Рождён {ДАТА_РОЖДЕНИЯ} Место рождения {МЕСТО_РОЖДЕНИЯ} Гражданство {СТРАНА}",
"G38": "Аренда на выходные ВУ: {ВУ_СЕРИЯ} / {ВУ_НОМЕР}",
"G39": "Заходи как {ЛОГИН} с паролем {ПАРОЛЬ}. Для запросов выдали ключ API {ТОКЕН}.",
"G40": "При выдаче ключей сверили водительское удостоверение {ВУ_СЕРИЯ} № {ВУ_НОМЕР}.",
"G41": "Запиши VIN {VIN} и госномер {ГОСНОМЕР}. В конверте полис ОСАГО {ОСАГО}, рядом ПТС {ПТС}.",
"G42": "Утром пришло заявление. Подписал {ИМЯ} {ОТЧЕСТВО} {ФАМИЛИЯ}.",
"G43": "У фирмы {ОРГАНИЗАЦИЯ} в графе «Отрасль» стоит «{ОТРАСЛЬ}». Из выписки: ИНН {ИНН_ЮЛ}, ОГРН {ОГРН}.",
"G44": "Driver's licence series {ВУ_СЕРИЯ}, number {ВУ_НОМЕР}. Scanned this morning.",
"G45": "Country of citizenship: {СТРАНА}. Born on {ДАТА_РОЖДЕНИЯ} in {МЕСТО_РОЖДЕНИЯ}.",
"G46": "Employee job title: {ДОЛЖНОСТЬ}. Salary: {ЗАРПЛАТА}. Personal tax ID {ИНН_ФЛ}, SNILS {СНИЛС}.",
"G47": "В путевом листе указали регион {МЕСТОПОЛОЖЕНИЕ}. Геолокация {ГЕОЛОКАЦИЯ}, почтовый индекс {ИНДЕКС}.",
"G48": "Для оплаты Карта {КАРТА_PAN} CVC {КАРТА_CVV} Срок действия {КАРТА_СРОК} ПИН карты {КАРТА_PIN}",
"G49": "Не забудь проверить ОГРН {ОГРН} и ИНН {ИНН_ЮЛ}. Поставщик {ОРГАНИЗАЦИЯ}, сфера деятельности — {ОТРАСЛЬ}.",
"G50": "Postcode {ИНДЕКС}, region {МЕСТОПОЛОЖЕНИЕ}. GPS coordinates: {ГЕОЛОКАЦИЯ}",
"G51": "В полисе ОСАГО {ОСАГО} указан VIN {VIN}. У машины госномер {ГОСНОМЕР} и ПТС {ПТС}.",
"G52": "Personal bank account {СЧЕТ} at {БАНК}. Routing code (БИК) {БИК}, correspondent a/c {КОРР_СЧЕТ}.",
"G53": "Получатель по договору {ОРГАНИЗАЦИЯ} ИНН {ИНН_ЮЛ} Р/с {РАСЧЕТНЫЙ_СЧЕТ} Банк {БАНК} Телефон {ТЕЛЕФОН}",
"G54": "Сайт {URL} не открывается. IP {IP}, MAC {MAC}. В запросе Cookie: {COOKIE}.",
"G55": "Отправление с уведомлением Город {ГОРОД} Улица {УЛИЦА} Дом и квартира {ДОМ_КВАРТИРА}",
"G56": "Card {КАРТА_PAN} expires {КАРТА_СРОК}. Security code (CVV) {КАРТА_CVV}, card PIN {КАРТА_PIN}.",
"G57": "Серию ВУ {ВУ_СЕРИЯ} не переписывай дважды. Номер ВУ {ВУ_НОМЕР}.",
"G58": "Новый контрагент {ОРГАНИЗАЦИЯ} Отрасль: {ОТРАСЛЬ} ИНН юрлица {ИНН_ЮЛ} ОГРН {ОГРН}",
"G59": "С подписью не ошиблись? Там {ФАМИЛИЯ} {ИМЯ} {ОТЧЕСТВО}.",
"G60": "На карте срок {КАРТА_СРОК}, номер {КАРТА_PAN}. Не путай код CVV {КАРТА_CVV} и PIN {КАРТА_PIN}.",
"G61": "Возврат физлицу Лицевой счёт {СЧЕТ} Банк {БАНК} БИК {БИК} Корр. счёт {КОРР_СЧЕТ}",
"G62": "Анкета Паспорт: серия {ПАСПОРТ_СЕРИЯ}, номер {ПАСПОРТ_НОМЕР} Выдан {ПАСПОРТ_КЕМ_ВЫДАН} Код подразделения {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ}",
"G63": "Код подразделения {ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ} не затёрт. Паспорт {ПАСПОРТ_СЕРИЯ} {ПАСПОРТ_НОМЕР}, кем выдан: {ПАСПОРТ_КЕМ_ВЫДАН}.",
}


def main():
    import json
    import re
    import hashlib
    from collections import Counter
    from pathlib import Path
    from string import Formatter

    path = Path(__file__).parent
    categories = {}
    for line in Path("extracted/docs/classes.md").read_text().splitlines():
        match = re.match(r"^\|[^|]*\(`([^`]+)`\)", line)
        if match:
            categories[match[1]] = line.rstrip("| ").rsplit("|", 1)[-1].strip()
    assert len(categories) == 51

    # Tighten only known ambiguous literal separators from observed texts:
    # passport series has two pairs; names are separate words; the street
    # follows the entire (possibly multi-segment) building/unit value.
    patterns = {
        "ПАСПОРТ_СЕРИЯ": r"\d{2} \d{2}",
        "ПАСПОРТ_НОМЕР": r"\d{6}",
        "ИМЯ": r"[^\s,]+", "ФАМИЛИЯ": r"[^\s,]+", "ОТЧЕСТВО": r"[^\s,]+",
        "ДОМ_КВАРТИРА": r"д\. \d+(?:, корп\. \d+)?(?:, кв\. \d+)?",
    }
    blind = [json.loads(line) for line in
             (path/"sol-extra-blind.jsonl").read_text().splitlines()]
    result, count = [], Counter()
    groups = set()
    for row in blind:
        groups.add(row["group"])
        original = row["text"]
        text = original.replace("\n"," ")
        regex = []
        kinds = []
        for literal,kind,_,_ in Formatter().parse(SPECS[row["group"]]):
            regex.append(re.escape(literal))
            if kind is not None:
                assert kind in categories
                regex.append("("+patterns.get(kind,r".+?")+")")
                kinds.append(kind)
        match = re.fullmatch("".join(regex),text)
        if match is None:
            raise ValueError(f"{row['id']} / {row['group']} did not fit the blind template")
        annotations = []
        for index,kind in enumerate(kinds,1):
            start,end = match.span(index)
            value = original[start:end]
            assert value.strip()==value and "\n" not in value,(row["id"],kind)
            annotations.append({"start":start,"end":end,"type":kind,"category":categories[kind]})
            count[kind]+=1
        result.append({"id":row["id"],"entities":annotations})
    assert groups == set(SPECS)
    assert len(result)==215 and len(count)==51
    payload = "".join(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n"
                      for r in result).encode()
    with (path/"sol-extra-second-annotation.jsonl").open("xb") as out:
        out.write(payload)
    print("reviewed",len(result),"groups",len(groups),"entities",sum(count.values()),
          "classes",len(count),"sha256",hashlib.sha256(payload).hexdigest())


if __name__=="__main__":
    main()
