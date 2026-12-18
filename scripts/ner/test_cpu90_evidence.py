import pytest

import cpu90_evidence as evidence


def resolve(text, initial=(), **kw):
    return evidence.apply(text, initial, evidence.candidates(text), **kw)


@pytest.mark.parametrize("intro,value,kind", [
    ("Track order no. ", "234567890123", "ИНН_ФЛ"),
    ("Артикул: ", "2345678901","ИНН_ЮЛ"),
    ("Номер чека ", "044532165", "БИК"),
    ("Штрих-код товара №", "1092357421871", "ОГРН"),
    ("Код отгрузки ", "40700000123456789012","РАСЧЕТНЫЙ_СЧЕТ"),
    ("Заявка на заказ ", "40817123456789012345","СЧЕТ"),
    ("Позиции по накладной ", "1000200030004000","КАРТА_PAN"),
    ("Transaction ID: ", "40810000123456789012","СЧЕТ"),
    ("Payment reference is ", "30101528315647679582","КОРР_СЧЕТ"),
    ("Tracking code 223-", "1234567890","ИНН_ЮЛ"),
    ("Дата открытия счета ", "06.01.2015","ДАТА_РОЖДЕНИЯ"),
    ("Invoice date = ", "2001-02-01","ДАТА_РОЖДЕНИЯ"),
    ("Установили пакет ", "1.5.0.12","IP"),
    ("Playback time ", "11:59:37:30:45:12","MAC"),
    ("Тайм-код ", "11:59:37:30:45:12","MAC"),
    ("Machine serial number ", "ZZZ8KT04548343003","VIN"),
    ("Отклонения, мм: ", "34.55, 17.50","ГЕОЛОКАЦИЯ"),
])
def test_unrelated(intro,value,kind):
    text = intro + value
    predictions = {(len(intro),len(text),kind)}
    assert not resolve(text,predictions)
    assert resolve(text,predictions,skip="labels") == predictions
    assert resolve(text,predictions,replace=False) == predictions


@pytest.mark.parametrize("intro,value,kind", [
    ("Данные квитанции. БИК ", "044532165", "БИК"),
    ("Заказ № 1. ИНН покупателя ", "123456789012","ИНН_ФЛ"),
    ("Номер электронного средства платежа ", "225-2001010202", "ЭСП"),
    ("Адрес в накладной: ", "100020", "ИНДЕКС"),
    ("Номер карты из заказа, PAN ", "1000100020002000","КАРТА_PAN"),
    ("Receipt to account ", "40700000123456789012","РАСЧЕТНЫЙ_СЧЕТ"),
    ("Заказ деталей по VIN: ", "ZZZ8KT04548343003","VIN"),
    ("Пакет отправлен на IP: ", "192.0.2.77","IP"),
    ("Привязать таймер к MAC: ", "11:59:37:30:45:12","MAC"),
    ("Местоположение, GPS ", "34.55, 17.50","ГЕОЛОКАЦИЯ"),
    ("Анкета для заказа. Дата рождения ", "01.01.1980","ДАТА_РОЖДЕНИЯ"),
])
def test_explicit(intro,value,kind):
    text = intro + value
    predictions = {(len(intro),len(text),kind)}
    assert resolve(text,predictions) == predictions


@pytest.mark.parametrize("text,value,kind", [
    ("Войдите как user-03 с новым паролем.", "user-03","ЛОГИН"),
    ("Use user_one to log in.", "user_one","ЛОГИН"),
    ("API-key: test_key_0909.", "test_key_0909","ТОКЕН"),
    ("Ключ доступа для входа test_key_0909.", "test_key_0909","ТОКЕН"),
    ("Назвали серию ВУ 99 АТ вслух.", "99 АТ","ВУ_СЕРИЯ"),
    ("Номер ЭПТС 001122334455667.", "001122334455667","ПТС"),
    ("Номер ЭСП получателя 150‑1234567890.", "150‑1234567890","ЭСП"),
    ("Debit card 0099 2255 3399 4499.", "0099 2255 3399 4499","КАРТА_PAN"),
    ("Security code (CVC2) 433.", "433","КАРТА_CVV"),
    ("Пин-код от карты 0005.", "0005","КАРТА_PIN"),
    ("Индекс для доставки 001010.", "001010","ИНДЕКС"),
    ("Страна проживания Киргизия.", "Киргизия","СТРАНА"),
    ("Место рождения — д. Чистый Ручей.", "д. Чистый Ручей","МЕСТО_РОЖДЕНИЯ"),
    ("Адрес: Ручейск, наб. Южного Ветра.", "Ручейск","ГОРОД"),
    ("В поле «Отрасль» указана «рубка леса».", "рубка леса","ОТРАСЛЬ"),
])
def test_capture(text,value,kind):
    a = text.index(value)
    assert resolve(text) == {(a,a+len(value),kind)}


@pytest.mark.parametrize("text", [
    "Login as test_03@example.net.",
    "Use text-1 to initialize.",
    "Loyalty card 1234 5678 9012 3456.",
    "Gift card 0011223344556677.",
    "SMS PIN для карты 0024.",
    "Без ЭПТС 012345678901234.",
    "Войти как администратор.",
])
def test_abstain(text):
    assert not resolve(text)


def test_replace_conflict_only_when_certain():
    text = "ЭПТС 012345678901234."
    old = {(5,20,"ТЕЛЕФОН")}
    assert resolve(text,old) == {(5,20,"ПТС")}
    assert resolve(text,old,replace=False) == old
    earlier = {(0,20,"ОРГАНИЗАЦИЯ")}
    assert resolve(text,earlier) == earlier
