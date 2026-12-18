"""Authored synthetic occupation/industry hard contrasts; no external data.

Run this module to validate the 500 pairs. Importing it performs no I/O.
Course and book titles are not entity classes in the target schema.
"""

import re
from collections import Counter

# Only the head changes case; all dependent words stay inside the entity.
_HEADS = {
    "lead": ("руководитель", "руководителя", "руководителю", "руководителем"),
    "engineer": ("инженер", "инженера", "инженеру", "инженером"),
    "editor": ("редактор", "редактора", "редактору", "редактором"),
    "analyst": ("аналитик", "аналитика", "аналитику", "аналитиком"),
    "coordinator": ("координатор", "координатора", "координатору", "координатором"),
}

_RU_JOBS = (
    ("lead", "группы проверки объяснимости прогнозов для сменных бригад"),
    ("lead", "лаборатории обратимого восстановления музейных макетов"),
    ("lead", "отдела контроля качества субтитров для тихих спектаклей"),
    ("lead", "службы сопровождения автономных тележек в закрытых оранжереях"),
    ("lead", "сектора согласования терминологии в двуязычных инструкциях"),
    ("engineer", "по испытаниям мягких захватов для хрупкой тары"),
    ("engineer", "по восстановлению журналов событий после разрыва связи"),
    ("engineer", "по калибровке датчиков влажности в учебных теплицах"),
    ("engineer", "по проверке отказоустойчивости стендов с воздушным охлаждением"),
    ("engineer", "по настройке тактильной обратной связи в тренажерах"),
    ("editor", "словаря неоднозначных команд для голосового интерфейса"),
    ("editor", "сопроводительных текстов к коллекциям звуковых миниатюр"),
    ("editor", "адаптированных описаний опытов для начинающих лаборантов"),
    ("editor", "двуязычных руководств по ремонту модульных светильников"),
    ("editor", "каталога условных обозначений для рельефных схем"),
    ("analyst", "причин повторных возвратов многооборотной упаковки"),
    ("analyst", "нагрузки на пункты совместного пользования инструментами"),
    ("analyst", "качества распознавания шепота в шумных помещениях"),
    ("analyst", "устойчивости расписаний при неполных заявках на обслуживание"),
    ("analyst", "расхождений между макетами и доступными версиями интерфейсов"),
    ("coordinator", "сменной проверки учебных роботов перед демонстрациями"),
    ("coordinator", "выдачи возвратных контейнеров для хрупких экспонатов"),
    ("coordinator", "подготовки бесшумных зон для записи аудиоописаний"),
    ("coordinator", "сверки версий инструкций при переходе между сменами"),
    ("coordinator", "полевых испытаний переносных стендов без подключения к сети"),
)

_EN_JOBS = (
    "senior engineer for reversible assembly of fragile display modules",
    "lead analyst for delayed feedback in shared tool libraries",
    "staff editor of plain language repair instructions",
    "principal coordinator for low noise rehearsal equipment",
    "quality specialist for tactile navigation prototype reviews",
    "shift supervisor for reusable packing insert inspection",
    "research engineer for soft grippers under uneven loads",
    "accessibility editor for spoken descriptions of moving exhibits",
    "reliability analyst for disconnected greenhouse monitoring stations",
    "technical lead for safe replay of interrupted device updates",
    "operations planner for shared calibration bench access",
    "validation engineer for whisper recognition in enclosed workshops",
    "release coordinator for bilingual maintenance manual bundles",
    "support specialist for adjustable training simulator controls",
    "process auditor for returns of modular storage trays",
    "documentation architect for reversible repair workflows",
    "test curator for ambiguous voice command collections",
    "service designer for quiet equipment lending counters",
    "field technician for portable battery free demonstration rigs",
    "risk analyst for overlapping maintenance handover windows",
    "materials specialist for reusable cushioning panel trials",
    "incident reviewer for partial event log recovery",
    "production scheduler for small batch relief map printing",
    "integration engineer for offline caption review consoles",
    "training supervisor for assisted inspection of delicate models",
)

_MIXED_JOBS = (
    "ведущий QA engineer по проверке тактильных панелей",
    "старший data analyst по возвратам учебных наборов",
    "координатор release readiness для автономных макетов",
    "редактор plain language инструкций к сменным кассетам",
    "инженер hardware validation для мягких манипуляторов",
    "руководитель команды offline support учебных стендов",
    "специалист human factors по бесшумным пультам",
    "аналитик service reliability для тепличных датчиков",
    "дизайнер accessible UX для рельефных каталогов",
    "куратор test coverage двуязычных голосовых команд",
    "инженер embedded diagnostics переносных экспозиций",
    "менеджер repair operations возвратной оснастки",
    "аудитор content quality адаптированных руководств",
    "планировщик field trials для складных тренажеров",
    "редактор audio description кинетических миниатюр",
    "эксперт incident review по неполным журналам",
    "координатор shift handover лабораторных комплектов",
    "инженер battery safety демонстрационных тележек",
    "аналитик demand forecasting общих мастерских",
    "специалист calibration workflow для учебных щупов",
    "руководитель prototype assurance малых климатических камер",
    "архитектор documentation pipeline ремонтных мастерских",
    "технолог soft tooling для многоразовых вкладышей",
    "куратор bilingual review описаний сложных опытов",
    "инженер edge testing для автономных счетчиков",
)

# Nominative, genitive, instrumental: complete industry noun phrases.
_RU_INDUSTRIES = (
    ("разработка", "разработки", "разработкой", "тактильных интерфейсов для учебных приборов"),
    ("производство", "производства", "производством", "многооборотных вкладышей для хрупких моделей"),
    ("обслуживание", "обслуживания", "обслуживанием", "автономных климатических стендов для оранжерей"),
    ("издание", "издания", "изданием", "адаптированных руководств по модульному ремонту"),
    ("проектирование", "проектирования", "проектированием", "бесшумных систем перемещения учебных экспонатов"),
    ("переработка", "переработки", "переработкой", "волокнистых остатков от изготовления макетов"),
    ("реставрация", "реставрации", "реставрацией", "разборных демонстрационных механизмов с мягким приводом"),
    ("аренда", "аренды", "арендой", "переносных комплектов для записи аудиоописаний"),
    ("доставка", "доставки", "доставкой", "возвратной оснастки для совместных мастерских"),
    ("печать", "печати", "печатью", "рельефных схем для доступных учебных наборов"),
    ("сборка", "сборки", "сборкой", "малошумных приводов для настольных тренажеров"),
    ("калибровка", "калибровки", "калибровкой", "портативных датчиков для закрытых теплиц"),
    ("оцифровка", "оцифровки", "оцифровкой", "коллекций механических учебных пособий"),
    ("упаковка", "упаковки", "упаковкой", "мелкосерийных керамических измерительных деталей"),
    ("диагностика", "диагностики", "диагностикой", "модульных светильников для реставрационных боксов"),
    ("ремонт", "ремонта", "ремонтом", "переносных установок для тихой вентиляции"),
    ("выпуск", "выпуска", "выпуском", "двуязычных аудиопособий по безопасной сборке"),
    ("прокат", "проката", "прокатом", "складных рабочих столов для выездных лабораторий"),
    ("монтаж", "монтажа", "монтажом", "разборных акустических кабин для учебных центров"),
    ("синтез", "синтеза", "синтезом", "биоразлагаемых покрытий для возвратных контейнеров"),
    ("тестирование", "тестирования", "тестированием", "офлайн-систем распознавания тихой речи"),
    ("консультирование", "консультирования", "консультированием", "мастерских по восстановлению сменных инструментов"),
    ("хранение", "хранения", "хранением", "чувствительных к влажности демонстрационных материалов"),
    ("выращивание", "выращивания", "выращиванием", "растительных волокон для формованных прокладок"),
    ("обучение", "обучения", "обучением", "операторов доступных сборочных тренажеров"),
)

_EN_INDUSTRIES = (
    "manufacturing of reusable inserts for delicate teaching models",
    "development of tactile controls for portable training rigs",
    "maintenance of autonomous greenhouse sensing equipment",
    "publishing of accessible guides to modular appliance repair",
    "rental of low noise recording booths for small workshops",
    "recycling of fibre residues from relief map production",
    "restoration of dismountable mechanical demonstration exhibits",
    "design of soft gripping systems for fragile packaging",
    "printing of raised diagrams for shared learning kits",
    "assembly of quiet drives for tabletop simulators",
    "calibration of portable humidity measurement modules",
    "digitisation of collections of mechanical teaching aids",
    "delivery of reusable fixtures to shared repair benches",
    "repair of modular lamps for conservation workspaces",
    "production of bilingual audio guides to safe assembly",
    "storage of moisture sensitive demonstration materials",
    "testing of offline systems for whispered speech recognition",
    "installation of removable acoustic partitions in training rooms",
    "cultivation of plant fibres for moulded protective pads",
    "fabrication of biodegradable coatings for returnable trays",
    "distribution of adjustable controls for accessible simulators",
    "refurbishment of portable ventilation equipment for quiet rooms",
    "consulting on recovery of interrupted equipment service workflows",
    "contract inspection of small batch ceramic measurement parts",
    "vocational training in assisted assembly of delicate mechanisms",
)

_MIXED_INDUSTRIES = (
    "разработка offline speech систем для тихих помещений",
    "производство soft grip модулей для хрупкой тары",
    "обслуживание edge sensing устройств в учебных теплицах",
    "издание plain language пособий по ремонту макетов",
    "аренда low noise кабин для аудиоописаний",
    "переработка reusable packaging после выездных показов",
    "реставрация hands-on экспонатов с разборными приводами",
    "проектирование accessible controls для настольных тренажеров",
    "печать tactile maps для учебных комплектов",
    "сборка modular lighting для реставрационных боксов",
    "калибровка humidity sensing модулей без сетевого питания",
    "оцифровка mechanical learning коллекций для мастерских",
    "доставка shared tooling в разборных контейнерах",
    "ремонт battery free стендов для демонстраций",
    "выпуск bilingual audio руководств по сборке",
    "хранение moisture sensitive материалов для макетирования",
    "тестирование embedded safety систем мягких манипуляторов",
    "монтаж quiet workspace перегородок для лабораторий",
    "выращивание plant fibre сырья для упаковки",
    "нанесение biodegradable coating на возвратные лотки",
    "прокат field testing комплектов для учебных центров",
    "восстановление modular ventilation установок для тихих зон",
    "консалтинг по repair workflow небольших мастерских",
    "контрактная проверка ceramic tooling для учебных станков",
    "обучение assisted assembly на доступных тренажерах",
)


def _families():
    jobs = tuple(
        tuple(f"{_HEADS[head][case]} {tail}" for head, tail in _RU_JOBS)
        for case in range(4)
    )
    industries = tuple(
        tuple(f"{row[case]} {row[3]}" for row in _RU_INDUSTRIES)
        for case in range(3)
    )
    # Each context describes a synthetic situation, never an actual person/company.
    return (
        ("job_ru_appointment", "ДОЛЖНОСТЬ", jobs[0],
         "В вымышленном штатном расписании сотруднику назначена должность {x}; испытательный срок уже завершен.",
         "В учебном каталоге открыт курс «{x}»; это название программы, а не должность слушателя."),
        ("job_ru_genitive", "ДОЛЖНОСТЬ", jobs[1],
         "В синтетическом кадровом кейсе обязанности {x} исполняет сотрудник по трудовому договору.",
         "Для курса выбрана тема «Заметки {x}»; кадровых сведений об авторе здесь нет."),
        ("job_ru_dative", "ДОЛЖНОСТЬ", jobs[2],
         "В учебной модели предприятия штатному {x} поручили приемку результата; речь о его работе.",
         "Курс назван «Письмо {x}»; адресат придуман как литературный прием, работник не описан."),
        ("job_ru_instrumental", "ДОЛЖНОСТЬ", jobs[3],
         "В выдуманной мастерской сотрудник работает {x}, а не просто изучает эту профессию.",
         "Название курса «Как стать {x}» обозначает обучение, а не занятость записавшегося."),
        ("job_ru_quoted_field", "ДОЛЖНОСТЬ", jobs[0],
         "В демонстрационной карточке работника поле «занимаемая должность» содержит «{x}»; кавычки относятся к значению поля.",
         "На странице самообучения заголовок «{x}» относится только к курсу; поле занятости оставлено пустым."),
        ("job_en_staff", "ДОЛЖНОСТЬ", _EN_JOBS,
         "In this fictional staffing scenario, the employee works as {x}; this is the current post.",
         "The course title is '{x}'; enrolment says nothing about the learner's employment."),
        ("job_en_contract", "ДОЛЖНОСТЬ", _EN_JOBS,
         "The mock employment contract lists '{x}' as the worker's appointed role, including the entire specialization.",
         "The training syllabus uses '{x}' as a module heading, not as anybody's contracted role."),
        ("job_mixed_staff", "ДОЛЖНОСТЬ", _MIXED_JOBS,
         "В вымышленной команде employee занимает позицию {x}; специализация входит в название должности.",
         "В training menu строка «{x}» является названием курса; она не описывает работу пользователя."),
        ("job_mixed_completed_course", "ДОЛЖНОСТЬ", _MIXED_JOBS,
         "В синтетическом HR-профиле actual role: {x}; обучение вынесено в отдельный раздел.",
         "В макете learning profile завершен курс «{x}»; actual role не указана."),
        ("job_ru_boundary", "ДОЛЖНОСТЬ", jobs[0],
         "На роль сотрудника в придуманном цехе записано: {x} (временно, до окончания наладки). Скобки описывают срок, не должность.",
         "Учебная тема записана так: «{x}» (семинар с разбором терминов). Скобки не превращают заголовок в кадровую запись."),
        ("industry_ru_activity", "ОТРАСЛЬ", industries[0],
         "В вымышленной карточке предприятия основной вид экономической деятельности: {x}; это профиль бизнеса.",
         "В вымышленной библиотеке книга «{x}» стоит на выставке; название не описывает отрасль издателя."),
        ("industry_ru_genitive", "ОТРАСЛЬ", industries[1],
         "Модельная фирма ведет бизнес в сфере {x}; речь именно об экономической деятельности.",
         "Книга называется «За кулисами {x}»; здесь приведен заголовок, а не профиль какой-либо фирмы."),
        ("industry_ru_instrumental", "ОТРАСЛЬ", industries[2],
         "В придуманном экономическом кейсе предприятие занимается {x} на коммерческой основе.",
         "В читательской подборке есть книга «Увлечение {x}»; это заглавие, а не сведения о предприятии."),
        ("industry_en_profile", "ОТРАСЛЬ", _EN_INDUSTRIES,
         "The fictional company's principal business activity is {x}; the description covers its full commercial scope.",
         "The invented book is titled '{x}'; its title does not establish the publisher's business sector."),
        ("industry_en_revenue", "ОТРАСЛЬ", _EN_INDUSTRIES,
         "In the mock company profile, the revenue-generating industry is listed as '{x}', with the qualifier included.",
         "In the mock reading list, '{x}' is a book title, with no business activity attributed to an organisation."),
        ("industry_mixed_profile", "ОТРАСЛЬ", _MIXED_INDUSTRIES,
         "В синтетической business card предприятия отрасль указана полностью: {x}; это коммерческий профиль.",
         "В синтетической reading list книга озаглавлена «{x}»; классификация бизнеса здесь отсутствует."),
        ("industry_mixed_translation", "ОТРАСЛЬ", _MIXED_INDUSTRIES,
         "В учебном company dossier поле business sector заполнено так: {x}; переводить терминологию не стали.",
         "В учебном book review сохранено авторское заглавие «{x}»; это не значение поля business sector."),
        ("industry_ru_quoted_field", "ОТРАСЛЬ", industries[0],
         "В макете анкеты организации поле «отрасль» заполнено значением «{x}»; это не наименование организации.",
         "В макете книжной карточки поле «название» заполнено значением «{x}»; это не отрасль организации."),
        ("industry_ru_title_correction", "ОТРАСЛЬ", industries[0],
         "Не название книги, а действительная отрасль предприятия в выдуманном примере: {x}.",
         "Не отрасль предприятия, а название книги в выдуманном примере: «{x}»."),
        ("industry_ru_boundary", "ОТРАСЛЬ", industries[0],
         "В условной справке профиль бизнеса: {x} (по индивидуальным заказам). Уточнение в скобках относится к режиму работы.",
         "В условной рецензии обсуждается книга «{x}» (с практическими заданиями). Уточнение в скобках относится к составу книги."),
    )


def pairs():
    """Yield exactly 500 deterministic (family, positive, contrast) triples."""
    for family, label, literals, positive, contrast in _families():
        for literal in literals:
            yield (
                family,
                positive.format(x=f"[[{label}|{literal}]]"),
                contrast.format(x=literal),
            )


def _validate():
    rows = list(pairs())
    assert rows == list(pairs()), "non-deterministic output"
    assert len(rows) == 500, len(rows)
    counts = Counter(family for family, _, _ in rows)
    assert len(counts) == 20 and set(counts.values()) == {25}, counts
    entity = re.compile(r"\[\[([^|\[\]]+)\|([^\[\]]+)\]\]")
    seen = set()
    plain_seen = set()
    labels = Counter()
    for family, positive, contrast in rows:
        assert all(isinstance(value, str) for value in (family, positive, contrast))
        matches = list(entity.finditer(positive))
        assert len(matches) == 1, (family, positive)
        match = matches[0]
        label, literal = match.groups()
        assert label in {"ДОЛЖНОСТЬ", "ОТРАСЛЬ"}, label
        labels[label] += 1
        assert positive.count(literal) == contrast.count(literal) == 1
        assert "[[" not in contrast and "]]" not in contrast
        assert "[[" not in entity.sub(lambda m: m[2], positive)
        assert "]]" not in entity.sub(lambda m: m[2], positive)
        for text in (positive, contrast):
            normalized = " ".join(text.casefold().split())
            plain = " ".join(entity.sub(lambda m: m[2], text).casefold().split())
            assert normalized not in seen, (family, text)
            assert plain not in plain_seen, (family, text)
            seen.add(normalized)
            plain_seen.add(plain)
    assert len(seen) == len(plain_seen) == 1000
    assert labels == {"ДОЛЖНОСТЬ": 250, "ОТРАСЛЬ": 250}, labels
    return counts, labels


if __name__ == "__main__":
    family_counts, label_counts = _validate()
    print("pairs=500 families=20 texts=1000 unique_plain_texts=1000")
    for name, count in sorted(family_counts.items()):
        print(f"{name}: {count}")
    for name, count in sorted(label_counts.items()):
        print(f"{name}: {count}")
