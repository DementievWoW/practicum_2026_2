import pytest
from cpu90_geography import extend


def span(text, value, kind):
    a = text.index(value)
    return a, a + len(value), kind


@pytest.mark.parametrize('text,value,kind', [
    ('Место рождения стоит отдельно: Кудринск.', 'Кудринск', 'МЕСТО_РОЖДЕНИЯ'),
    ('Уроженка населённого пункта Олёшино.', 'Олёшино', 'МЕСТО_РОЖДЕНИЯ'),
    ('Birthplace line reads “ст. Сизая Балка”.', 'ст. Сизая Балка', 'МЕСТО_РОЖДЕНИЯ'),
    ('Населённый пункт, в котором родился заявитель | Трясинино', 'Трясинино', 'МЕСТО_РОЖДЕНИЯ'),
    ('Country recorded as New Zealand.', 'New Zealand', 'СТРАНА'),
    ('Страна в анкете — Аргентина.', 'Аргентина', 'СТРАНА'),
    ('В графе местоположения стоит «Серый бор».', 'Серый бор', 'МЕСТОПОЛОЖЕНИЕ'),
    ('The nearby landmark is Crowford.', 'Crowford', 'МЕСТОПОЛОЖЕНИЕ'),
    ('Точка лежит рядом. Ориентир | река Медная.', 'река Медная', 'МЕСТОПОЛОЖЕНИЕ'),
    ('Подпись «Низкий холм» относится к месту наблюдения.', 'Низкий холм', 'МЕСТОПОЛОЖЕНИЕ'),
    ('It appears beside Новый остров on the map.', 'Новый остров', 'МЕСТОПОЛОЖЕНИЕ'),
    ('Выпишите: Берегово, ул. Садовая, д. 5, кв. 6.', 'Берегово', 'ГОРОД'),
    ('Label: Woodbury, Birch Road, 17, Apt 2.', 'Woodbury', 'ГОРОД'),
    ('Город назначения | Роговск Почтовый индекс | 123456', 'Роговск', 'ГОРОД'),
    ('дом 48, кв. 11, Садовый переулок Круталово, 123456', 'Круталово', 'ГОРОД'),
])
def test_proposals(text, value, kind):
    assert extend(text, set()) == {span(text, value, kind)}


@pytest.mark.parametrize('text', [
    'Not birthplace: Liverpool.', 'Country recorded as Unknown.',
    'На карте местоположение неизвестно.', 'Наша встреча — Река.',
    'Каталог: Берегово, ул. Садовая, рисунок 5.',
])
def test_no_match(text):
    assert extend(text, set()) == set()


def test_conflicts_and_offsets():
    text = 'Местоположение\u00a0Серый бор, страна Россия.'
    expected = span(text, 'Серый бор', 'МЕСТОПОЛОЖЕНИЕ')
    old = span(text, 'Местоположение\u00a0Серый бор', 'МЕСТОПОЛОЖЕНИЕ')
    unrelated = span(text, 'Россия', 'СТРАНА')
    assert extend(text, {old, unrelated}) == {expected, unrelated}
    crossing = span(text, 'Серый бор, страна', 'ОРГАНИЗАЦИЯ')
    assert extend(text, {crossing, unrelated}) == {crossing, unrelated}
