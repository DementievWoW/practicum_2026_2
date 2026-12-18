"""Rule-based ФАМИЛИЯ / ИМЯ / ОТЧЕСТВО spans without a morphological library.

First names come from a built-in list of case forms, patronymics and surnames
from suffix patterns. Roles follow from the order of tokens inside a run of
two or three adjacent name tokens (words and initials).
"""
import re

MASCULINE = """
Александр Алексей Анатолий Андрей Антон Аркадий Артём Артем Борис Вадим Валентин Валерий Василий
Виктор Виталий Владимир Владислав Вячеслав Геннадий Георгий Григорий Даниил Данил Денис Дмитрий
Евгений Егор Иван Игорь Илья Кирилл Константин Лев Леонид Максим Марат Марк Матвей Михаил Никита
Николай Олег Павел Пётр Петр Роман Руслан Сергей Станислав Степан Тимур Фёдор Федор Фока Юрий
Ярослав Яков Адам Айрат Алмаз Амир Аслан Бек Глеб Давид Захар Ильяс Карим Касым Керим Магомед Мирон
Мурат Назар Радик Рашид Ринат Рустам Самат Сармат Сейран Семён Семен Султан Таймураз Тарас Тигран
Тихон Фархад Филипп Хамза Шамиль Эдуард Эльдар Эмиль Эрнест Ян Алан Арсен Ашот Ваграм Вардан Гагик
Гамлет Геворг Данияр Джамбул Ерлан Жан Ибрагим Ильдар Ильшат Кайрат Камиль Карен Леван Манвел
Марсель Мераб Мурад Нерсес Ованес Олжас Ораз Ренат Ролан Саид Сакен Самвел Саркис Серго Славик
Тамерлан Урал Фарит Халил Шакир Эдгар Юсуп Якуб Владлен Артур Аристарх Афанасий Бронислав
Вениамин Викентий Гавриил Герасим Даниил Демид Дорофей Еремей Ефим Захар Игнат Иннокентий Иосиф
Ипполит Казимир Клавдий Корнилий Лавр Лазарь Лука Макар Мануил Модест Моисей Наум Нестор Никанор
Орест Осип Пантелей Парамон Платон Прохор Савелий Серафим Сидор Созонт Соломон Терентий Трофим
Устин Феоктист Феофан Ферапонт Фрол Харитон Чеслав Эраст Юлиан
""".split()

FEMININE = """
Алевтина Александра Алёна Алена Алина Алла Анастасия Ангелина Анжела Анна Арина Белла Валентина
Валерия Вера Вероника Виктория Виталина Галина Дарья Диана Дина Екатерина Елена Елизавета Евгения
Жанна Зинаида Зоя Инна Ирина Ия Карина Кира Клавдия Ксения Лариса Лидия Лилия Любовь Людмила
Маргарита Марина Мария Милана Надежда Наталия Наталья Нелли Нина Оксана Олеся Ольга Полина Раиса
Регина Роза Светлана Снежана София Софья Таисия Тамара Татьяна Ульяна Эльвира Юлия Яна Ярослава
Айгуль Айжан Акбота Алия Амина Анара Асель Асия Ботагоз Гаухар Динара Жанар Зарема Зульфия Индира
Камила Лейла Мадина Макпал Малика Маржан Меруерт Назгуль Нарина Нургуль Сабина Сайра Сауле Сезим
Толкын Умут Фатима Шолпан Ырысты Элина Ясмина Агнесса Аделаида Адриана Аза Аида Аксинья Акулина
Алиса Альбина Амалия Амелия Анаит Анеля Анфиса Аполлинария Ариадна Ассоль Ася Аэлита Беатриса Берта
Богдана Бэлла Ванда Варвара Василиса Васса Венера Веста Вида Викторина Виолета Владлена Габриэлла
Ганна Гаяне Гелена Гертруда Глафира Гражина Грета Дайна Далида Дамира Дана Дарина Дебора Джамиля
Джульетта Долорес Домна Дора Ева Евдокия Ефросинья Жаклин Жаннет Зарина Земфира Злата Иветта Ивона
Ида Изабелла Изольда Илона Ильмира Инесса Инга Ингрид Ирена Искра Калерия Капитолина Каролина
Катарина Клара Кларисса Клементина Конкордия Кристина Лада Лаура Леокадия Леся Лиана Лилиана Лия
Лолита Луиза Лукерья Любава Люсьена Магдалина Майя Мальвина Марианна Марика Марта Марфа Матрёна
Мелания Милена Милослава Мира Мирослава Моника Муза Надия Наиля Неля Ника Нинель Нонна Одетта
Онисия Офелия Павлина Пальмира Памела Патриция Пелагея Прасковья Пульхерия Рада Рамзия Рената
Римма Роксана Ростислава Рузана Руфина Сабрина Сания Сара Святослава Северина Серафима Сильвия
Симона Станислава Стелла Сусанна Тахмина Тереза Тина Томила Урсула Фаина Фарида Федора Фелиция
Флора Фотина Харита Хильда Христина Цветана Чулпан Шакира Шарлотта Эвелина Элеонора Эльза Эмилия
Эмма Эра Эсмеральда Эстер Юлиана Юнона Ядвига Ясна
""".split()

_CONSONANT = ("", "а", "у", "ом", "ем", "е", "ы", "и", "ам", "ям", "ах", "ях", "ой", "ей")
_Y_STEM = ("й", "я", "ю", "ем", "е", "и", "ям", "ях", "ой", "ей")
_A_STEM = ("а", "ы", "е", "у", "ой", "ою", "ам", "ах")
_IA_STEM = ("ия", "ии", "ию", "ией", "иею", "иям", "иях")
_YA_STEM = ("я", "и", "е", "ю", "ей", "ею", "ям", "ях")
_SPECIAL = {
    "Илья": ("Иль", ("я", "и", "е", "ю", "ёй", "ей", "ям", "ях")),
    "Никита": ("Никит", _A_STEM),
    "Фока": ("Фок", _A_STEM),
    "Лев": ("Льв", _CONSONANT),
    "Павел": ("Павл", _CONSONANT),
    "Пётр": ("Петр", _CONSONANT),
    "Любовь": ("Любов", ("ь", "и", "ью")),
}
_SIBILANTS = "жшчщгкх"


def _forms(name):
    if name in _SPECIAL:
        stem, endings = _SPECIAL[name]
        return {name, *(stem + ending for ending in endings)}
    if name[-1] == "й":
        return {name, *(name[:-1] + ending for ending in _Y_STEM)}
    if name[-1] == "а":
        stem = name[:-1]
        endings = tuple("и" if ending == "ы" and stem[-1] in _SIBILANTS else ending for ending in _A_STEM)
        return {name, *(stem + ending for ending in endings)}
    if name[-1] == "я":
        stem = name[:-1]
        endings = _IA_STEM if stem[-1] == "и" else _YA_STEM
        return {name, *(stem + ending for ending in endings)}
    return {name, *(name + ending for ending in _CONSONANT)}


FIRST_NAMES = frozenset(form.lower() for name in (*MASCULINE, *FEMININE) for form in _forms(name))

PATRONYMIC = re.compile(
    r"[А-ЯЁ][а-яё]{2,}?(?:(?:ов|ев|ёв)ич(?:а|у|ем|е)?|(?:ов|ев|ёв)н(?:а|ы|е|у|ой)|"
    r"ич(?:а|у|ем|е)?|ичн(?:а|ы|е|у|ой)|иничн(?:а|ы|е|у|ой))"
)
_SURNAME_CORE = (
    r"(?:(?:ов|ев|ёв|ин|ын)(?:а|у|ом|ем|ой|е|ы|и|ам|ям|ах|ях|ым|им|ыми|ими|ую|юю)?|"
    r"(?:ск|цк)(?:ий|ой|ая|ое|ие|ого|его|им|ым|ом|ем|ую|юю|ии|ию|ией|их|ых|ими|ыми)|"
    r"(?:ко|ук|юк|чук|чик|ник|арь|ич|ман|берг|штейн|манн|ашвили|швили|дзе|ян|янц|заде|оглу|кызы|бек|хан)"
    r"(?:а|у|ом|ем|е|ы|и|ам|ям|ах|ях|ой|ей|ым|им|ыми|ими|ую|юю)?)"
)
SURNAME = re.compile(rf"[А-ЯЁ][а-яё]+{_SURNAME_CORE}(?:-[А-ЯЁа-яё][а-яё]*{_SURNAME_CORE})?")
# Surname shapes that ordinary words almost never imitate: the -ов/-ев/-ин type and
# the indeclinable or patronymic-like endings, without the adjective type (-ский)
# that organisation names such as «Московский Кредитный» share with surnames.
_ENDINGS = r"(?:а|у|ом|ем|е|ы|и|ам|ям|ах|ях|ой|ей|ым|им|ыми|ими|ую|юю)?"
STRONG_SURNAME = re.compile(
    r"[А-ЯЁ][а-яё]+(?:(?:ов|ев|ёв|ин|ын)|(?:ко|ук|юк|чук|чик|арь|ич|ман|берг|штейн|манн|ашвили|швили|дзе|ян|янц|"
    r"заде|оглу|кызы|бек|хан))" + _ENDINGS +
    r"(?:-[А-ЯЁа-яё][а-яё]+)?"
)
ADJECTIVE_SURNAME = re.compile(r"(?:ск|цк)(?:ий|ой|ая|ое|ие|ого|его|им|ым|ом|ем|ую|юю|ии|ию|ией|их|ых|ими|ыми)$")

TOKEN = re.compile(r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁа-яё][а-яё]+)*|[А-ЯЁ]\.")

STOPWORDS = frozenset("""
Банк Счёт Счет Карта Паспорт ИНН ОГРН БИК Сумма Держатель Номер Срок Клиент Сотрудник Пользователь
Адрес Телефон Сайт Тел Моб Оклад Должность Отрасль Организация Корр Расчётный Расчетный Лицевой
Юридический Юр Дата Кем Код Место СНИЛС Полис Серия Водительское Госномер ПТС Управляющий Генеральный
Контактное Работник Собственник Табельный Анкета Карточка Данные Заявка Привязка Реквизиты Полное
КПП Почта Поддержка Коллеги Тема От Кому Заранее Скриншот Ваш Учётная Учетная Ошибка После Приложение
Запрос Ответ Интеграция Терминал Склад Машину Релиз Новое Проверка ЕГРЮЛ Готово Спасибо Уважаемый
Добрый Привет Сменился Проживаю Временно Системный Старший Утро День Вечер Ночь Понедельник Вторник
Среда Четверг Пятница Суббота Воскресенье Январь Февраль Март Апрель Май Июнь Июль Август Сентябрь
Октябрь Ноябрь Декабрь Москва Россия РФ СССР ЕС США СНГ Общество Компания Фирма Завод Фабрика Школа
Университет Институт Больница Поликлиника Аптека Магазин Ресторан Кафе Отель Гостиница Аэропорт Вокзал
Станция Улица Проспект Переулок Бульвар Шоссе Набережная Проезд Площадь Микрорайон Квартал Дом Корпус
Строение Квартира Офис Помещение Подъезд Этаж Комната Кабинет Здание Сооружение Объект Территория
Участок Земля Лес Поле Река Озеро Море Город Село Деревня Посёлок Поселок Станица Хутор Аул Район
Область Край Республика Округ Регион Страна Мир Свет Восток Запад Юг Север Центр Верх Низ Право Лево
Налог Налоги Пенсия Страховка Кредит Ипотека Вклад Депозит Перевод Платёж Платеж Оплата Заказ Заявление
Договор Контракт Соглашение Акт Счёт-фактура Накладная Доверенность Приказ Распоряжение Уведомление
Письмо Сообщение Звонок Встреча Совещание Конференция Семинар Тренинг Курс Экзамен Тест Зачёт Зачет
Отпуск Больничный Командировка Стажировка Испытание Приём Прием Увольнение Найм Резюме Анкета Опрос
Отчёт Отчет Баланс Прибыль Убыток Доход Расход Бюджет Смета План Прогноз Анализ Исследование Разработка
Проект Программа Система Модуль Сервис Приложение Сайт Портал Платформа Интерфейс База Данные Архив
Файл Документ Форма Шаблон Таблица Список Реестр Каталог Справочник Классификатор Код Номер Индекс
Ключ Пароль Логин Токен Сессия Куки Доступ Права Роль Учётная Запись Профиль Аккаунт Кабинет Настройки
Параметры Конфигурация Версия Сборка Релиз Обновление Установка Настройка Подключение Соединение Сеть
Сервер Клиент Узел Шлюз Маршрутизатор Коммутатор Порт Протокол Адрес Маска Шлюз Домен Хост Имя
""".split())

# Months, weekdays and a few other words are also given names. A run that holds
# one of them is still a name run («Пахомов Август Якубович», «Ермаков Мир
# Демидович»), so they must not cancel the run the way a field label does.
SOFT_STOPWORDS = frozenset("""
Январь Февраль Март Апрель Май Июнь Июль Август Сентябрь Октябрь Ноябрь Декабрь
Понедельник Вторник Среда Четверг Пятница Суббота Воскресенье Мир
""".split())

# Settlement and street words. A surname-looking word right after one of them is
# a place name («Село Иваново»), not a person.
PLACE_MARKERS = frozenset("""
Город Село Деревня Посёлок Поселок Станица Хутор Аул Район Область Край Республика Округ Регион
Страна Улица Проспект Переулок Бульвар Шоссе Набережная Проезд Площадь Микрорайон Квартал
""".split())

# Words that look like surnames but never name a person: epithets and the
# names of roles («Гражданин Рустам Юрьевич»).
NOT_NAMES = frozenset("""
Разумник Мудрец Простак Хитрец Ловкай Смышленник
Гражданин Господин Госпожа Заявитель Покупатель Продавец Арендатор Арендодатель Заемщик Заёмщик
Получатель Плательщик Налогоплательщик Участник Представитель Абонент Заказчик Исполнитель
Подрядчик Страхователь Вкладчик Пенсионер Студент Ученик Пациент Оператор Курьер Менеджер
Мужчина Женщина Продавщица Покупательница
Отдел Отделение Департамент Управление Служба Филиал Дирекция Администрация Комиссия Комитет
""".split())


def is_first_name(token):
    return token.lower() in FIRST_NAMES


def is_patronymic(token):
    return PATRONYMIC.fullmatch(token) is not None


def is_surname(token):
    # Many first names end in -ина/-ева and would otherwise read as surnames.
    return SURNAME.fullmatch(token) is not None and not is_first_name(token)


def is_strong_surname(token):
    return (STRONG_SURNAME.fullmatch(token) is not None and ADJECTIVE_SURNAME.search(token) is None
            and not is_first_name(token))


# Words that stand before a surname in street names and never are first names.
TITLES = frozenset("""
академик генерал маршал космонавт герой лётчик инженер профессор адмирал капитан майор полковник
лейтенант сержант солдат пилот штурман механик машинист строитель металлург шахтёр нефтяник химик
физик геолог врач учитель писатель поэт композитор художник архитектор скульптор режиссёр актёр певец
танцор спортсмен чемпион президент министр конструктор изобретатель учёный путешественник основатель
князь граф барон царь император король хан эмир шах бек паша ходжа мулла шейх имам раввин патриарх
митрополит архиепископ епископ священник монах старец пророк святой блаженный преподобный мученик
праведник юродивый целитель знахарь
""".split())
_TITLE_ENDINGS = ("ом", "ем", "ой", "ей", "ам", "ям", "ах", "ях", "у", "ю", "а", "я", "е", "и", "ы")


def is_title(token):
    word = token.lower()
    if word in TITLES:
        return True
    for ending in _TITLE_ENDINGS:
        if word.endswith(ending):
            stem = word[:-len(ending)]
            if stem in TITLES or (ending == "я" and stem + "й" in TITLES):
                return True
    return False


def runs(text, start=0, end=None):
    """Groups of adjacent name tokens: [(start, end, token, kind)], kind in word/initial."""
    end = len(text) if end is None else end
    groups, current, previous_end, previous_kind = [], [], None, None
    for match in TOKEN.finditer(text, start, end):
        kind = "initial" if match[0][-1] == "." else "word"
        gap = text[previous_end:match.start()] if previous_end is not None else None
        joined = gap == " " or (gap == "" and previous_kind == "initial" and kind == "initial")
        if current and not joined:
            groups.append(current)
            current = []
        current.append((match.start(), match.end(), match[0], kind))
        previous_end, previous_kind = match.end(), kind
    if current:
        groups.append(current)
    return groups


def _filter_stopwords(parts):
    """Drop field labels from a run of tokens.

    A label in the middle of a run used to cancel the whole run, which lost
    names like «Пахомов Август Якубович» (Август is a month) and «Ермаков Мир
    Демидович». Months and weekdays stay, they are given names too.
    """
    return [part for part in parts
            if not (part[3] == "word" and part[2] in STOPWORDS and part[2] not in SOFT_STOPWORDS)]


def _case_slots(token):
    """Grammatical slots a token can occupy, guessed by its ending."""
    word = token.lower()
    if word.endswith(("а", "я")):
        return frozenset(("nom", "gen"))
    if word.endswith(("у", "ю")):
        return frozenset(("dat",))
    if word.endswith(("ом", "ем", "ём")):
        return frozenset(("ins",))
    if word.endswith(("ы", "и")):
        return frozenset(("gen",))
    if word.endswith(("ой", "ей")):
        return frozenset(("gen", "prep"))
    if word.endswith("е"):
        return frozenset(("prep",))
    return frozenset(("nom",))


def assign(parts, anchored=False):
    """Roles for a run of two or three tokens. Returns [(start, end, class)] or []."""
    if not 2 <= len(parts) <= 3:
        return []
    parts = _filter_stopwords(parts)
    if not 2 <= len(parts) <= 3:
        return []
    words = [part for part in parts if part[3] == "word"]
    initials = [part for part in parts if part[3] == "initial"]
    patronymics = [part for part in words if is_patronymic(part[2])]
    if len(patronymics) > 1:
        return []
    if patronymics:
        patronymic = patronymics[0]
        others = [part for part in parts if part is not patronymic and part[2] not in NOT_NAMES]
        if len(initials) == 1:
            remaining = [part for part in others if part[3] == "word"]
            if len(remaining) != 1 or not (is_surname(remaining[0][2]) or anchored):
                return []
            return [(*initials[0][:2], "ИМЯ"), (*patronymic[:2], "ОТЧЕСТВО"), (*remaining[0][:2], "ФАМИЛИЯ")]
        if len(others) == 1:
            other = others[0]
            if is_first_name(other[2]):
                return [(*other[:2], "ИМЯ"), (*patronymic[:2], "ОТЧЕСТВО")]
            if is_surname(other[2]):
                return [(*patronymic[:2], "ОТЧЕСТВО"), (*other[:2], "ФАМИЛИЯ")]
            if not is_title(other[2]) and not other[2] in NOT_NAMES:
                # An unknown word in front of a patronymic is a first name:
                # «Остромир Геннадиевич», «Мир Демидович».
                return [(*other[:2], "ИМЯ"), (*patronymic[:2], "ОТЧЕСТВО")]
            return []
        if len(others) != 2:
            return []
        first, second = others
        if is_surname(second[2]) and not is_surname(first[2]):
            name, surname = first, second
        elif is_surname(first[2]) and not is_surname(second[2]):
            surname, name = first, second
        elif is_first_name(second[2]) and not is_first_name(first[2]):
            surname, name = first, second
        elif is_first_name(first[2]) and not is_first_name(second[2]):
            name, surname = first, second
        elif is_strong_surname(first[2]) != is_strong_surname(second[2]):
            surname, name = (first, second) if is_strong_surname(first[2]) else (second, first)
        elif not initials and parts.index(patronymic) == 1:
            # A patronymic between two words means Имя Отчество Фамилия.
            name, surname = first, second
        elif not initials and (parts.index(patronymic) == 2 or anchored):
            # A patronymic after two words means Фамилия Имя Отчество.
            if not anchored and not (is_surname(first[2]) or is_strong_surname(first[2])):
                return []
            surname, name = first, second
        else:
            return []
        return [(*name[:2], "ИМЯ"), (*patronymic[:2], "ОТЧЕСТВО"), (*surname[:2], "ФАМИЛИЯ")]
    if len(initials) == 2:
        if len(words) != 1 or not (is_surname(words[0][2]) or anchored):
            return []
        return [(*initials[0][:2], "ИМЯ"), (*initials[1][:2], "ОТЧЕСТВО"), (*words[0][:2], "ФАМИЛИЯ")]
    if initials:
        if len(initials) != 1 or len(words) != 1 or not (is_surname(words[0][2]) or anchored):
            return []
        return [(*initials[0][:2], "ИМЯ"), (*words[0][:2], "ФАМИЛИЯ")]
    if len(words) != 2:
        return []
    first, second = words
    if ADJECTIVE_SURNAME.search(first[2]) or ADJECTIVE_SURNAME.search(second[2]):
        # «Московский Кредитный»: an organisation, not a person.
        return []
    first_known, second_known = is_first_name(first[2]), is_first_name(second[2])
    if first[2] in NOT_NAMES or second[2] in NOT_NAMES:
        # «Разумник Свечин»: only the surname names a person.
        if first[2] in NOT_NAMES and (is_surname(second[2]) or anchored):
            return [(*second[:2], "ФАМИЛИЯ")]
        if second[2] in NOT_NAMES and (is_surname(first[2]) or anchored):
            return [(*first[:2], "ФАМИЛИЯ")]
        return []
    if (not first_known and not second_known and not is_surname(first[2]) and is_surname(second[2])
            and _case_slots(first[2]).isdisjoint(_case_slots(second[2]))):
        # «Выдана Воронцову»: the first word is a verb in the nominative, the
        # second one a surname in another case. Only the surname is a name.
        return [(*second[:2], "ФАМИЛИЯ")]
    if first_known and not second_known:
        return [(*first[:2], "ИМЯ"), (*second[:2], "ФАМИЛИЯ")]
    if second_known and not first_known:
        return [(*second[:2], "ИМЯ"), (*first[:2], "ФАМИЛИЯ")]
    if first_known and second_known:
        name, surname = (second, first) if is_surname(first[2]) and not is_surname(second[2]) else (first, second)
        return [(*name[:2], "ИМЯ"), (*surname[:2], "ФАМИЛИЯ")]
    if anchored:
        if is_strong_surname(first[2]) != is_strong_surname(second[2]):
            name, surname = (second, first) if is_strong_surname(first[2]) else (first, second)
            return [(*name[:2], "ИМЯ"), (*surname[:2], "ФАМИЛИЯ")]
        if is_surname(first[2]) != is_surname(second[2]):
            name, surname = (second, first) if is_surname(first[2]) else (first, second)
            return [(*name[:2], "ИМЯ"), (*surname[:2], "ФАМИЛИЯ")]
        return [(*first[:2], "ФАМИЛИЯ"), (*second[:2], "ИМЯ")]
    # A surname of the -ов/-ев/-ин type next to a word that is no surname tells which one is the first name.
    if is_strong_surname(first[2]) and not is_surname(second[2]) and not is_title(second[2]):
        return [(*first[:2], "ФАМИЛИЯ"), (*second[:2], "ИМЯ")]
    if is_strong_surname(second[2]) and not is_surname(first[2]) and not is_title(first[2]):
        return [(*first[:2], "ИМЯ"), (*second[:2], "ФАМИЛИЯ")]
    return []


def find_names(text, start=0, end=None, anchored=False):
    """All name spans in text[start:end] as [(start, end, class)]."""
    result = []
    for group in runs(text, start, end):
        result.extend(_group_names(text, group, anchored))
    return result


def _group_names(text, group, anchored):
    """Name spans of one run of adjacent tokens.

    A run can be longer than a name: «Выдана Воронцову Аверьяну
    Ефстафьевичу» holds a verb in front of the name. Windows of three tokens
    are tried in turn and the first window that yields roles wins.
    """
    kept = _filter_stopwords(group)
    if 2 <= len(kept) <= 3:
        found = assign(kept, anchored)
        if found:
            return found
    elif len(kept) > 3:
        for offset in range(len(kept) - 2):
            window = kept[offset:offset + 3]
            # A window of unknown words is a phrase, not a name: it needs a
            # known first name or a surname shape to be worth a look.
            if not any(is_first_name(part[2]) or is_strong_surname(part[2]) for part in window):
                continue
            found = assign(window, anchored)
            if found:
                return found
    return _lone_surname(text, group, kept)


def _previous_word(text, pos):
    """The last word before pos, or None."""
    words = re.findall(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё-]*", text[:pos])
    return words[-1] if words else None


def _lone_surname(text, group, kept):
    """«Уважаемый Иванов»: one surname-shaped token next to a stopword."""
    if len(kept) != 1:
        return []
    part = kept[0]
    token = part[2]
    if part[3] != "word" or token in NOT_NAMES or token in PLACE_MARKERS or token in SOFT_STOPWORDS:
        return []
    if not is_strong_surname(token):
        return []
    neighbours = [other[2] for other in group if other is not part]
    neighbour = neighbours[0] if neighbours else _previous_word(text, part[0])
    if neighbour is None or neighbour not in STOPWORDS or neighbour in PLACE_MARKERS:
        return []
    return [(*part[:2], "ФАМИЛИЯ")]
