from cpu90_employment import extend


def test_fields():
    t = 'Моя должность — кадровый инспектор. Отрасль деятельности указана как рыболовство.'
    assert {(t[a:b], k) for a,b,k in extend(t, set())} == {
        ("кадровый инспектор", "ДОЛЖНОСТЬ"), ("рыболовство", "ОТРАСЛЬ")}


def test_english():
    t = 'Current position on file: product editor. Sector: crop farming. Salary: 90 000 EUR per month.'
    assert {(t[a:b], k) for a,b,k in extend(t, set())} == {
        ("product editor", "ДОЛЖНОСТЬ"), ("crop farming", "ОТРАСЛЬ")}


def test_rent():
    t = 'Monthly premises rent comes to $3,100 per month.'
    a = t.index('$')
    assert not extend(t, {(a, len(t)-1, "ЗАРПЛАТА")})


def test_question_and_real_salary():
    t = "Должность и зарплата сотрудника?\nУказаны аренда жилья и оклад 73000 рублей."
    expected = {(t.index("73000"), len(t)-1, "ЗАРПЛАТА")}
    assert extend(t, expected) == expected


def test_vacancy_status():
    assert not extend("The position is no longer vacant. Должность занята.",set())
