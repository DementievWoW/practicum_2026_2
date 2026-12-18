import pytest

import cpu90_scope as scope


@pytest.mark.parametrize("text,label,value", [
    ("ВУ серия 24 РО и номер 333333.","ВУ_НОМЕР","333333"),
    ("Паспорт РФ, серия и номер?\n— 11 01 № 022033.","ПАСПОРТ_СЕРИЯ","11 01"),
    ("Паспорт РФ, серия и номер?\n— 11 01 № 022033.","ПАСПОРТ_НОМЕР","022033"),
    ("licence_series=\"00 ХУ\"","ВУ_СЕРИЯ","00 ХУ"),
    ("licence_number=\"000173\"","ВУ_НОМЕР","000173"),
    ("подразделение. Subdivision code 000‑015.","ПАСПОРТ_КОД_ПОДРАЗДЕЛЕНИЯ","000‑015"),
    ("Vehicle title (ПТС): 00 ЦА 001298.","ПТС","00 ЦА 001298"),
    ("OSAGO policy НУУ 0000000314.","ОСАГО","НУУ 0000000314"),
    ("Банк и SWIFT?\n— Банк «Маяк», DEMOZZ0Q.","SWIFT","DEMOZZ0Q"),
    ("Electronic payment ID (ЭСП) | 200-0911122233","ЭСП","200-0911122233"),
    ("Card no. Number 0000-0000-0000-0001.","КАРТА_PAN","0000-0000-0000-0001"),
    ("Срок и CVC?\n— 06/30 / 077.","КАРТА_CVV","077"),
    ("Срок и CVC?\n— 06/30 / 077.","КАРТА_СРОК","06/30"),
    ("Где родились?\r\n— пос. Дальние Берега.","МЕСТО_РОЖДЕНИЯ","пос. Дальние Берега"),
    ("Дата рождения заявителя 01.02.1991.","ДАТА_РОЖДЕНИЯ","01.02.1991"),
    ("Откуда родом и когда родились?\n— г. Равнинск, 14.07.1977.","ДАТА_РОЖДЕНИЯ","14.07.1977"),
    ("Фамилия               | Ветрокрылов","ФАМИЛИЯ","Ветрокрылов"),
    ("Имя               | Митрофан","ИМЯ","Митрофан"),
    ("Адрес доставки: г. Туманный Край, д. 104.","ГОРОД","г. Туманный Край"),
    ("Улица — просп. Новых Горизонтов","УЛИЦА","просп. Новых Горизонтов"),
    ("Логин и пароль?\n— desk-17, !Cold_55.","ЛОГИН","desk-17"),
    ("Логин и пароль?\n— desk-17, !Cold_55.","ПАРОЛЬ","!Cold_55"),
    ("— Токен и cookie?\n— demokey_000222.\n— q=off00001.","COOKIE","q=off00001"),
    ("Cookie сеанса session=demo_007.","COOKIE","session=demo_007"),
    ("Токен нового API demo_98765abcd.","ТОКЕН","demo_98765abcd"),
    ("Зарплата 52000 GBP per year.","ЗАРПЛАТА","52000 GBP per year"),
    ("Organization = \"ООО «Морской Свет»\"","ОРГАНИЗАЦИЯ","ООО «Морской Свет»"),
    ("Job in the recycling sector.","ОТРАСЛЬ","recycling"),
])
def test_fields(text,label,value):
    a = text.index(value)
    output = scope.apply(text,set(),scope.candidates(text))
    assert (a,a+len(value),label) in output


@pytest.mark.parametrize("intro,value,kind,remove", [
    ("Версия прошивки ","7.10.1.15","IP",True),
    ("Kernel version: ","7.10.1.15","IP",True),
    ("Для версии ПО IP: ","7.10.1.15","IP",False),
    ("Доступ по IP ","10.4.0.17","IP",False),
    ("Permission role: ","content editor","ДОЛЖНОСТЬ",True),
    ("Job role: ","content editor","ДОЛЖНОСТЬ",False),
    ("Дата поставки — ","6 июня 2034 года","ДАТА_РОЖДЕНИЯ",True),
    ("Дата рождения: ","6 июня 1974 года","ДАТА_РОЖДЕНИЯ",False),
])
def test_semantic_exclusions(intro,value,kind,remove):
    text = intro+value
    base = {(len(intro),len(text),kind)}
    assert scope.apply(text,base,[]) == (set() if remove else base)


@pytest.mark.parametrize("text", [
    "Дата рождения заявителя 31.02.1994.",
    "Нужен SWIFT. Код товара ABCDZZ0Z.",
    "Never password: demo1234.",
    "Не ПТС: 00 УА 000313.",
    "Цена тарифа 5400 GBP per month.",
    "Номер заказа 1234000012340000.",
    "Username is missing.",
    "Поле password → [test#004].",
])
def test_no_proposals(text):
    assert not list(scope.candidates(text))
