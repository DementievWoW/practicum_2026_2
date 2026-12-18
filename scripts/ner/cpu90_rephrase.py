"""Paired template sensitivity probe. Never train or select thresholds on these controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import cpu90_unseen as source
from cpu90_diversity import fingerprint
from cpu90_external_overlap import rows, digest, norm, BASE, CONTROLS, ROOT
from cpu90_sol_audit import PANEL, save

# Five alternative positive scenes per theme. The old negatives remain identical.
ALTERNATIVES = """
roster
Запишите в пропуск ФИО полностью — @last @first @middle.|Родилась я @dob, по паспорту у меня серия @pcode и номер @pid.
Guest card for @first @middle @last|Born on @dob / number as printed in the Russian passport: @pcode @pid
— Кто из гостей потерял паспорт с серией @pcode и номером @pid?|— @last @first @middle. Дата её рождения — @dob.
Анкета участницы: @first @middle @last|Паспорт РФ № @pcode @pid|День, месяц и год рождения: @dob
Check this name against the manifest: @last, @first @middle.|DOB @dob. Copy of domestic passport enclosed (series @pcode / no. @pid).

origin
Родом я из населённого пункта с названием «@town».|На первой странице паспорта указано, кем выдан документ: @issued (код @dept).
The passport stamp bears the issuing office number @dept and its name: @issued.|Place of birth on the next page: @town
Выписка из паспорта|Рождение зарегистрировано в графе «Место рождения» как «@town».|Подразделение, выдавшее паспорт: @issued / @dept
— Где вы родились?|— @town. Паспорт мне выдали здесь: @issued. Шифр подразделения @dept.
В строке о рождении указано место «@town». Ниже две записи из паспорта:|код выдавшего подразделения @dept|наименование органа «@issued»

staff
Работаю в @firm, в трудовой записано «@job».|Мой заработок составляет @wage. Предприятие специализируется на следующем: @branch.
Employer: @firm. Business activity: @branch.|I work there as a @job. Gross pay comes to @wage.
@first @last принята в @firm на должность «@job».|Профиль предприятия — @branch. Ей согласовали оклад в размере @wage.
За мной в штате @firm закрепили ставку «@job».|Расчёт зарплаты ведут из суммы @wage. Направление бизнеса — @branch.
В анкете о работе я указала @firm. Чем занимается компания? @branch.|Как называется моя должность? @job. Сколько мне платят? @wage

renewal
Привязываю карту с номером @card. На ней напечатано VALID THRU @until.|Обратная сторона, три цифры для проверки платежа: @secret.
The payment card reads @card on the front and expires in @until.|I typed @secret into the card security code box.
Уточняю данные банковской карты.|@card — её номер, @until — последний месяц действия. На полосе для подписи код @secret.
— До какого месяца карта @card будет работать?|— До @until включительно. Для оплаты в интернете нужен ещё CVC, он у меня @secret.
Send the receipt to @mail. Debit card @card, valid through @until.|The three digits on its reverse are @secret.

kiosk
Банкомат принимает карту с пин-кодом @pin.|Для входа в профиль использую пару логин/пароль: @user / @pass
Cash withdrawal instructions: @pin is the PIN assigned to your debit card.|Sign in online as @user using the password @pass.
К банковской карте приложили запечатанный листок с кодом для банкомата: @pin.|Войти на сайт можно с именем @user, пароль для входа — @pass.
Моя учётная запись называется @user. Секретная фраза для входа — @pass.|При снятии денег с карты набираю ПИН @pin.
Сайт: логин для входа @user, стартовый пароль @pass.|Отдельная памятка к карте: не сообщайте никому свой ПИН (@pin).

incident
Запрос к @link авторизован ключом @key.|Значение с именем из cookie авторизации скопировано целиком: @session
Request target: @link|X-API-Key: @key|Cookie: @session
Из сетевого журнала: @link|Пара из заголовка Cookie для этого сеанса — @session. Токен доступа к ресурсу — @key.
Адрес проблемной страницы в браузере — @link.|К ней уходит API-токен «@key» и идентификатор сеанса в Cookie «@session».
Please invalidate @key, our API credential for @link.|The matching browser session was identified by the cookie @session.

return
На конверте адрес доставки написали так:|@postal / @city / @road / @house
The postal code is @postal. Address for delivery:|@road, @house|Town or city: @city
Куда отправить оригинал? Улица: @road, @house.|В поле населённого пункта укажите «@city», а почтовый индекс у нас @postal.
Доставка почтой в населённый пункт @city по адресу @road, @house.|На конверте внизу слева поставьте индекс @postal.
@city — так пишется город в адресе получателя.|Строка адреса: @road, @house. Почтовый код для сортировки: @postal

field
Подпись к точке маршрута — @area. Страну на карте выбрали такую: @country.|Географические координаты метки (@point).
We mapped @area during our trip. The country was @country.|Position saved by the GPS receiver: @point.
— Какая страна указана в полевом журнале? — @country.|— А где стояли? — @area. Вот что показывает GPS: @point.
На карте ищите объект с названием «@area». Он отмечен в стране @country.|На маркере записано @point, это широта и долгота.
Please pin @area at latitude and longitude @point.|The country in the map legend is @country.

reimbursement
Для выплаты на счёт @savings отправляю свои номера:|страховой (СНИЛС) @pension, налоговый (ИНН) @tax.
My reimbursement form has three entries:|SNILS no. @pension / tax ID for an individual @tax / personal bank account @savings
@last @first @middle просит выплатить компенсацию на личный счёт № @savings.|У неё ИНН @tax и страховой номер СНИЛС @pension.
Сверьте у физического лица пару ИНН / СНИЛС: @tax / @pension.|Сумму зачислите на банковский счёт получателя @savings.
Назову мой СНИЛС: @pension. Мой идентификатор налогоплательщика — @tax.|Для получения денег я открыла счёт в банке: @savings.

register
Получатель платежа @firm, его расчётный счёт № @current.|Налоговые реквизиты юрлица: ИНН @corp / ОГРН @reg.
The certificate shows the company's primary registration number @reg.|Corporate taxpayer ID: @corp. Settlement account for the company: @current.
В реестре юрлиц по ИНН @corp нашлась запись с ОГРН @reg.|Для оплаты по договору у компании открыт р/с № @current.
Вместо карточки фирмы высылаю реквизиты в строку.|ИНН организации @corp, основной госномер регистрации юрлица @reg, счёт предприятия @current.
Название поставщика по уставу — @firm.|Его ИНН и ОГРН соответственно @corp и @reg. Платить на расчётный счёт @current.

routing
У обслуживающего банка @bank два реквизита для проверки:|банковский идентификационный код @route, корсчёт № @clearing.
Receiving institution: @bank. The BIK for domestic transfers is @route.|Funds go via the bank's correspondent account no. @clearing.
Перевод обработал @bank. БИК этого банка — @route.|Скопировала его к/с из справочника: @clearing.
Запросили название банка и БИК. Ответ: @bank / @route.|Код для корреспондентского счёта банка указан целиком: @clearing.
@route — это БИК кредитной организации @bank.|Её корреспондентский счёт для платежей — @clearing.

remit
В разделе международных переводов введите @foreign в строке IBAN.|Банк получателя ищется по SWIFT-коду @swift.
The beneficiary gave me @foreign as the IBAN.|The bank can also be found by its SWIFT identifier @swift.
Для зарубежной оплаты пишу одним сообщением:|@swift — SWIFT банка|@foreign — номер счёта в формате IBAN
— В каком виде нужен счёт? — IBAN: @foreign.|— А международный банковский код? — BIC/SWIFT: @swift.
Please route the wire to the account identified by IBAN @foreign.|Use @swift for the bank's BIC.

ownership
При сверке документов на авто записали реквизиты паспорта ТС: @pts.|На раме выбит VIN-код @vehicle. На знаке автомобиля @plate.
The car with licence plate @plate has vehicle identification number @vehicle.|Its title document is recorded as ПТС № @pts.
В акте передачи автомобиля указаны три строки:|номерной знак — @plate|идентификационный номер машины — @vehicle|ПТС № @pts
Авто с VIN-кодом @vehicle числится под номером @plate.|Сняли копию паспорта транспортного средства № @pts.
@plate — регистрационный номер авто. @vehicle — его VIN.|Данные из паспорта автомобиля (ПТС): @pts.

insurance
Страхователь показал полис ОСАГО № @motor.|Данные из прав водителя в нём такие: @dcode № @did.
Under compulsory motor insurance (OSAGO) I have policy @motor.|Driver's licence series @dcode, licence number @did.
@first @last допущена к управлению по страховке ОСАГО @motor.|На её правах напечатано @dcode @did.
В моих правах на вождение серия @dcode и номер @did.|Нужна ли их копия для продления ОСАГО № @motor?
Прошу принять полис обязательного автострахования ОСАГО серии и номера @motor.|Прилагаю копию ВУ: @dcode / @did.

wallet
Электронный кошелёк привязан к телефону @call и почте @mail.|На странице «Электронное средство платежа» вижу номер @purse.
You can reach me at @call or at @mail about the e-wallet.|The electronic payment instrument is registered under @purse.
@purse — это идентификатор моего ЭСП.|Для уточнения пишите @mail, в рабочее время звоните @call.
В поле «Электронное средство платежа» у меня стоит @purse.|Новый контакт для звонков @call, для писем @mail.
Адрес для ответа @mail, мобильный @call.|Номер, присвоенный электронному средству платежа, — @purse.

interface
Пакеты с адреса @ip идут от сетевой карты с MAC-адресом @mac.
Network adapter @mac (MAC) now uses @ip as its IP.
В ARP-кеше напротив IP @ip значится физический адрес узла @mac.
В отчёте на @link посмотрите пару сетевых адресов устройства:|MAC-адрес @mac, IP-адрес @ip.
Send the network log to @mail.|The DHCP server assigned @ip to the interface whose hardware address is @mac.
"""


def variants():
    known = list(rows(PANEL.parent/"cpu90-16/unseen.jsonl"))
    if source.generate() != known:
        raise ValueError("Unseen data changed")
    alts = {}
    for block in ALTERNATIVES.strip().split("\n\n"):
        topic, *patterns = block.splitlines()
        assert len(patterns) == 5
        for i, pattern in enumerate(patterns,1):
            alts[f"{topic}-{i}"] = pattern
    assert len(alts) == 80
    lookup = {name:key for key,name in source.TYPES.items()}
    revised = []
    for row in known:
        if not row["entities"]:
            revised.append(row)
            continue
        values = {lookup[e["type"]]:row["text"][e["start"]:e["end"]] for e in row["entities"]}
        pattern = alts[row["family"]]
        assert len(values) == len(row["entities"]) and "$" not in pattern
        other = dict(row,**source.render(pattern,values))
        assert sorted(fingerprint(other)[2]) == sorted(fingerprint(row)[2])
        assert fingerprint(other)[1] != fingerprint(row)[1]
        revised.append(other)
    return known,revised


def audit(known,revised):
    meta = source.describe(revised)
    assert source.describe(known)["class_counts"] == meta["class_counts"]
    texts = {norm(r["text"]) for r in revised if r["entities"]}
    templates = {fingerprint(r)[1] for r in revised if r["entities"]}
    refs = [BASE/"ml_scraber/c200/train.jsonl", *(BASE/key for key in CONTROLS),
            PANEL.parent/"cpu90-19/pilot.jsonl", PANEL/"additional.jsonl", PANEL/"reviewed.jsonl",
            ROOT/"extracted/example_dataset/public/input/text_input.jsonl"]
    overlap = {}
    for path in refs:
        full = masked = 0
        for r in rows(path):
            full += norm(r["text"]) in texts
            if r.get("entities") and all("type" in e for e in r["entities"]):
                masked += fingerprint(r)[1] in templates
        overlap[str(path.relative_to(ROOT))] = dict(full=full,masked=masked)
        if full or masked:
            raise ValueError(f"Exact collision in {path}")
    meta.update(positive_rewrites=len(texts), positive_templates=len(templates),
                original_sha256=digest(PANEL.parent/"cpu90-16/unseen.jsonl"),
                positive_overlap=overlap, code_sha256=digest(Path(__file__)))
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    folder = p.parse_args().out
    original,rewrite = variants()
    meta = audit(original,rewrite)
    path = folder/"rewrite.jsonl"
    with path.open("x",encoding="utf-8") as f:
        for record in rewrite:
            print(json.dumps(record,ensure_ascii=False),file=f)
    save(folder/"rewrite-manifest.json",dict(meta,sha256=digest(path)))
    print("Paired documents",len(rewrite),"templates",meta["positive_templates"])
