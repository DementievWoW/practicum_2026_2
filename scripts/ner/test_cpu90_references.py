import pytest

from cpu90_references import extend


def tokens(text, values):
    return {(text.index(value), text.index(value) + len(value), label) for value, label in values}


@pytest.mark.parametrize('text,remove', [
    ('Трек посылки 510-1234567890, адрес доставки уточнить.', ('1234567890', 'ОСАГО')),
    ('номер бандероли — 40800000012345678901', ('40800000012345678901', 'СЧЕТ')),
    ('Товарным кодом 1056789012345.', ('1056789012345', 'ОГРН')),
    ('Серийный номер оборудования AB1CD234EF5678901.', ('AB1CD234EF5678901', 'VIN')),
    ('В журнале заводской номер AB1CD234EF5678901.', ('AB1CD234EF5678901', 'VIN')),
    ('Артикуле AB1CD234EF5678901 опечатка.', ('AB1CD234EF5678901', 'VIN')),
    ('Фискальный признак 040123456.', ('040123456', 'БИК')),
    ('Transaction 30100000000012345678, bank details below.', ('30100000000012345678', 'КОРР_СЧЕТ')),
    ('Инвентарный код из старой базы 40700000000001234567.', ('40700000000001234567', 'РАСЧЕТНЫЙ_СЧЕТ')),
    ('Enter 40800000012345678901 in the tracking field.', ('40800000012345678901', 'СЧЕТ')),
    ('Отслеживание отправления | 40800000012345678901', ('40800000012345678901', 'СЧЕТ')),
    ('ячейку на складе указали А123ВС52', ('А123ВС52', 'ГОСНОМЕР')),
    ('номер выставленного счёта на оплату 40700000000001234567', ('40700000000001234567', 'РАСЧЕТНЫЙ_СЧЕТ')),
    ('номер вагона;штрихкод;номер отгрузки\n5555555555 ; 1056789012345 ; 40700000000001234567', ('1056789012345', 'ОГРН')),
    ('Order number 1234\u00a05678 1234 5678', ('1234\u00a05678 1234 5678', 'КАРТА_PAN')),
])
def test_removes_reference(text, remove):
    assert extend(text, tokens(text, [remove])) == set()


def test_keeps_adjacent_personal_values_and_original_offsets():
    text = '🙂 Номер заказа — 401234567890; ИНН 012345678901. Invoice IBAN DE1234567890. Индекс 765432.'
    remove = [('401234567890', 'ИНН_ФЛ')]
    keep = [('012345678901', 'ИНН_ФЛ'), ('DE1234567890', 'IBAN'), ('765432', 'ИНДЕКС')]
    assert extend(text, tokens(text, remove + keep)) == tokens(text, keep)


def test_keeps_payment_details_and_unowned_classes():
    text = 'Банковский счёт 40800000012345678901. Order: 1234. Invoice: card PIN 5678.'
    keep = [('40800000012345678901', 'СЧЕТ'), ('1234', 'КАРТА_PIN'), ('5678', 'КАРТА_PIN')]
    assert extend(text, tokens(text, keep)) == tokens(text, keep)


@pytest.mark.parametrize("heading", ["Адрес в накладной", "Адрес в заказе", "Address on the invoice"])
def test_address_context(heading):
    t = f"{heading}: 283804, город Орлово."
    keep = tokens(t,[("283804","ИНДЕКС")])
    assert extend(t,keep) == keep
