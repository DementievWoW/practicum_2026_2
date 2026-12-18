"""Synthetic explicit disclosures versus nonpersonal mentions; no inference.

Each family has 25 pairs. All people and situations in the generated texts
are fictional; no names, personal identifiers, or external data are used.
"""


# Parallel RU/EN literals: quoted values do not require inflection by templates.
_HEALTH = (
    ("бронхиальная астма", "bronchial asthma"),
    ("сахарный диабет второго типа", "type 2 diabetes"),
    ("мигрень с аурой", "migraine with aura"),
    ("железодефицитная анемия", "iron deficiency anemia"),
    ("аллергия на пенициллин", "penicillin allergy"),
    ("атопический дерматит", "atopic dermatitis"),
    ("ревматоидный артрит", "rheumatoid arthritis"),
    ("хронический синусит", "chronic sinusitis"),
    ("гипотиреоз", "hypothyroidism"),
    ("артериальная гипертензия", "arterial hypertension"),
    ("целиакия", "celiac disease"),
    ("непереносимость лактозы", "lactose intolerance"),
    ("синдром сухого глаза", "dry eye syndrome"),
    ("псориаз", "psoriasis"),
    ("обструктивное апноэ сна", "obstructive sleep apnea"),
    ("хроническая бессонница", "chronic insomnia"),
    ("сезонный аллергический ринит", "seasonal allergic rhinitis"),
    ("глаукома", "glaucoma"),
    ("катаракта", "cataract"),
    ("остеопороз", "osteoporosis"),
    ("язвенный колит", "ulcerative colitis"),
    ("эпилепсия", "epilepsy"),
    ("паническое расстройство", "panic disorder"),
    ("генерализованное тревожное расстройство", "generalized anxiety disorder"),
    ("биполярное аффективное расстройство", "bipolar disorder"),
)

_POLITICAL = (
    ("поддержка парламентской демократии", "support for parliamentary democracy"),
    ("социал-демократические взгляды", "social democratic views"),
    ("либеральный конституционализм", "liberal constitutionalism"),
    ("политический консерватизм", "political conservatism"),
    ("демократический социализм", "democratic socialism"),
    ("зелёная политическая ориентация", "green political orientation"),
    ("политический либертарианизм", "political libertarianism"),
    ("республиканские политические убеждения", "republican political beliefs"),
    ("поддержка конституционной монархии", "support for constitutional monarchy"),
    ("политический федерализм", "political federalism"),
    ("поддержка прямой демократии", "support for direct democracy"),
    ("анархистские политические взгляды", "anarchist political views"),
    ("христианско-демократические взгляды", "Christian democratic political views"),
    ("аграрные политические взгляды", "agrarian political views"),
    ("политический прогрессизм", "political progressivism"),
    ("поддержка многопартийности", "support for a multiparty system"),
    ("поддержка светского государства", "support for a secular state"),
    ("политический антиавторитаризм", "political anti-authoritarianism"),
    ("поддержка муниципального самоуправления", "support for municipal self-government"),
    ("политический интернационализм", "political internationalism"),
    ("политический коммунализм", "political communalism"),
    ("поддержка пропорционального представительства", "support for proportional representation"),
    ("поддержка разделения властей", "support for the separation of powers"),
    ("поддержка демократического конфедерализма", "support for democratic confederalism"),
    ("поддержка ненасильственных политических реформ", "support for nonviolent political reform"),
)

_RELIGIOUS = (
    ("православное христианство", "Orthodox Christianity"),
    ("католическое христианство", "Catholic Christianity"),
    ("лютеранское христианство", "Lutheran Christianity"),
    ("реформатское христианство", "Reformed Christianity"),
    ("баптистское вероисповедание", "Baptist faith"),
    ("методистское вероисповедание", "Methodist faith"),
    ("квакерское вероисповедание", "Quaker faith"),
    ("англиканское христианство", "Anglican Christianity"),
    ("суннитский ислам", "Sunni Islam"),
    ("шиитский ислам", "Shia Islam"),
    ("ибадитский ислам", "Ibadi Islam"),
    ("ортодоксальный иудаизм", "Orthodox Judaism"),
    ("реформистский иудаизм", "Reform Judaism"),
    ("консервативный иудаизм", "Conservative Judaism"),
    ("буддизм тхеравады", "Theravada Buddhism"),
    ("буддизм махаяны", "Mahayana Buddhism"),
    ("буддизм ваджраяны", "Vajrayana Buddhism"),
    ("дзен-буддизм", "Zen Buddhism"),
    ("вайшнавизм", "Vaishnavism"),
    ("шиваизм", "Shaivism"),
    ("шактизм", "Shaktism"),
    ("сикхизм", "Sikhism"),
    ("джайнизм", "Jainism"),
    ("зороастризм", "Zoroastrianism"),
    ("вера бахаи", "the Baha'i faith"),
)

_PHILOSOPHICAL = (
    ("стоицизм", "Stoicism"),
    ("эпикуреизм", "Epicureanism"),
    ("экзистенциализм", "existentialism"),
    ("философский прагматизм", "philosophical pragmatism"),
    ("философский рационализм", "philosophical rationalism"),
    ("философский эмпиризм", "philosophical empiricism"),
    ("философский скептицизм", "philosophical skepticism"),
    ("этический утилитаризм", "ethical utilitarianism"),
    ("этика добродетели", "virtue ethics"),
    ("деонтологическая этика", "deontological ethics"),
    ("этический консеквенциализм", "ethical consequentialism"),
    ("светский гуманизм", "secular humanism"),
    ("философский натурализм", "philosophical naturalism"),
    ("философский материализм", "philosophical materialism"),
    ("философский идеализм", "philosophical idealism"),
    ("критический реализм", "critical realism"),
    ("моральный реализм", "moral realism"),
    ("моральный антиреализм", "moral anti-realism"),
    ("этический плюрализм", "ethical pluralism"),
    ("этика заботы", "care ethics"),
    ("этический эгалитаризм", "ethical egalitarianism"),
    ("философский персонализм", "philosophical personalism"),
    ("философский абсурдизм", "philosophical absurdism"),
    ("философский компатибилизм", "philosophical compatibilism"),
    ("философский фаллибилизм", "philosophical fallibilism"),
)

# family, class, vocabulary, language, explicit disclosure, nonpersonal control.
# {value} is the only slot, and only its explicit-disclosure occurrence is tagged.
_FAMILIES = (
    (
        "health_discharge_article", "ЗДОРОВЬЕ", _HEALTH, "ru",
        ('В вымышленной выписке взрослого пациента диагноз «{value}» указан прямо; '
        'это сведения о его здоровье, а не заголовок приложенного обзора.'),
        ('В вымышленном макете выписки раздел «{value}» содержит только тематический '
        'обзор; поля пациента пусты, диагноз ни одному человеку не указан.'),
    ),
    (
        "health_self_report_glossary", "ЗДОРОВЬЕ", _HEALTH, "en",
        ('In a fictional interview, an adult says, "My confirmed condition is '
        '{value}"; the editor preserves this self-report, not a glossary quotation.'),
        ('In a fictional interview guide, the glossary entry "{value}" explains '
        'terminology; there is no interviewee response and no personal health claim.'),
    ),
    (
        "health_filled_blank_form", "ЗДОРОВЬЕ", _HEALTH, "mixed",
        ('Синтетическая анкета: adult respondent лично заполнил поле condition '
        'значением «{value}»; запись относится к его текущему здоровью, не к подсказке.'),
        ('Синтетическая анкета: поле condition не заполнено; «{value}» напечатано '
        'в placeholder, adult respondent ничего о своём здоровье не сообщил.'),
    ),
    (
        "health_confirmed_teaching_topic", "ЗДОРОВЬЕ", _HEALTH, "ru",
        ('В вымышленной сцене врач подтвердил взрослой пациентке диагноз «{value}» '
        'и внёс именно её результат в заключение; учебные темы идут отдельно.'),
        ('В вымышленной сцене врач выбрал «{value}» как тему учебного разбора; '
        'пациентки в этой сцене нет, индивидуальных результатов не приводится.'),
    ),
    (
        "health_record_search_query", "ЗДОРОВЬЕ", _HEALTH, "en",
        ('A fictional adult patient has a verified chart entry: "{value}". '
        'The entry states that patient\'s condition explicitly, independently of any search history.'),
        ('A fictional search exercise uses the query "{value}" to retrieve reviews; '
        'no patient record is present, and the query says nothing about a searcher\'s health.'),
    ),
    (
        "political_declaration_essay", "ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ", _POLITICAL, "ru",
        ('В вымышленном диалоге взрослая участница прямо заявляет: «Моя политическая '
        'позиция: {value}»; она описывает собственные взгляды, не содержание эссе.'),
        ('В вымышленном диалоге разбирается эссе «{value}»; участница не сообщает '
        'свою политическую позицию, а тема текста не приписывается читателям.'),
    ),
    (
        "political_response_unselected_option", "ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ", _POLITICAL, "en",
        ('In a fictional survey, an adult respondent selected "{value}" as their '
        'own political position and explicitly confirmed the selection; this is a completed answer.'),
        ('In a fictional survey draft, "{value}" is an unselected answer option; '
        'the response remains blank, so no adult\'s political position is recorded.'),
    ),
    (
        "political_personal_note_catalogue", "ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ", _POLITICAL, "mixed",
        ('Fictional adult, запись от первого лица: «Мои political beliefs: {value}». '
        'Редактор фиксирует прямое самоописание, не вывод из перечня прочитанного.'),
        ('Fictional catalogue, рубрика political beliefs: «{value}». '
        'Это тематический раздел библиографии, без личной записи и без убеждений читателя.'),
    ),
    (
        "political_attested_position_debate", "ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ", _POLITICAL, "en",
        ('A fictional adult speaker expressly affirms "{value}" as a political '
        'belief they hold; the debate transcript distinguishes this statement from assigned arguments.'),
        ('A fictional debate syllabus assigns "{value}" as a proposition to analyze; '
        'no speaker endorses it, and an assigned argument is not a personal political belief.'),
    ),
    (
        "political_current_view_translation", "ПОЛИТИЧЕСКИЕ_ВЗГЛЯДЫ", _POLITICAL, "mixed",
        ('В вымышленной bilingual-сцене взрослый собеседник подтвердил: «{value} '
        'точно выражает мою нынешнюю политическую позицию»; это не переводческое упражнение.'),
        ('В вымышленном translation exercise фраза «{value}» дана для сравнения '
        'вариантов перевода; сведений о политической позиции переводящего нет.'),
    ),
    (
        "religious_confession_reference", "РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ", _RELIGIOUS, "ru",
        ('В вымышленной беседе взрослый участник сообщил: «Моя вера: {value}». '
        'Это его прямое указание вероисповедания, а не пересказ справочника.'),
        ('В вымышленной беседе обсуждается справочная статья «{value}»; '
        'вероисповедание участника не названо и из чтения статьи не выводится.'),
    ),
    (
        "religious_filled_field_hint", "РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ", _RELIGIOUS, "en",
        ('In a fictional adult\'s completed form, the personal faith field contains '
        '"{value}", entered and affirmed by that adult rather than supplied as a hint.'),
        ('In a fictional blank form, "{value}" appears only as a hint beneath '
        'the personal faith field; no answer or respondent\'s religious belief is supplied.'),
    ),
    (
        "religious_avowal_exhibition", "РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ", _RELIGIOUS, "mixed",
        ('Синтетическая сцена, adult visitor: «Моё собственное вероисповедание: '
        '{value}». Это явное признание веры; посещение экспозиции здесь ничего не доказывает.'),
        ('Синтетическая exhibition label: «{value}» обозначает тему витрины. '
        'Adult visitor не сообщает о своей вере; посещение экспозиции здесь ничего не доказывает.'),
    ),
    (
        "religious_self_description_course", "РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ", _RELIGIOUS, "ru",
        ('В вымышленной аудиосцене взрослая рассказчица недвусмысленно говорит: '
        '«Я исповедую {value}»; это её религиозное самоописание, не название курса.'),
        ('В вымышленном плане курса заголовок «{value}» относится к истории религий; '
        'личная вера рассказчицы не обсуждается, выбор курса её не устанавливает.'),
    ),
    (
        "religious_belief_statement_keyword", "РЕЛИГИОЗНЫЕ_УБЕЖДЕНИЯ", _RELIGIOUS, "en",
        ('A fictional adult author writes, "I personally profess {value}"; '
        'this is an explicit statement of their faith, not an indexing decision.'),
        ('A fictional index lists "{value}" as a subject keyword for a comparative '
        'chapter; the keyword does not state the author\'s or indexer\'s faith.'),
    ),
    (
        "philosophy_credo_chapter", "ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ", _PHILOSOPHICAL, "ru",
        ('В вымышленном дневнике взрослого автора сказано: «Моё личное философское '
        'убеждение: {value}»; это собственное кредо, а не оглавление книги.'),
        ('В вымышленном оглавлении книги раздел «{value}» посвящён истории идей; '
        'никакого дневникового признания или личного философского кредо здесь нет.'),
    ),
    (
        "philosophy_endorsement_seminar", "ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ", _PHILOSOPHICAL, "en",
        ('In a fictional seminar transcript, an adult participant states, '
        '"My own philosophical commitment is {value}"; the statement is not a role-play assignment.'),
        ('In a fictional seminar outline, "{value}" is a theory scheduled for '
        'critical discussion; no participant\'s own philosophical commitment is stated.'),
    ),
    (
        "philosophy_answer_empty_questionnaire", "ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ", _PHILOSOPHICAL, "mixed",
        ('Вымышленный взрослый респондент заполнил worldview field: «{value}», '
        'явно назвав это своим философским убеждением; это ответ, не пример в интерфейсе.'),
        ('В вымышленном questionnaire поле worldview пусто; «{value}» показано '
        'лишь как example value, а личного философского убеждения респондент не указал.'),
    ),
    (
        "philosophy_personal_adherence_dictionary", "ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ", _PHILOSOPHICAL, "ru",
        ('В вымышленном письме взрослая собеседница пишет: «Я лично разделяю '
        '{value} как философское убеждение»; редактор сохраняет её прямое утверждение.'),
        ('В вымышленной словарной статье термин «{value}» получает определение; '
        'редактор не приписывает это философское убеждение ни составителю, ни читателю.'),
    ),
    (
        "philosophy_explicit_worldview_reading_list", "ФИЛОСОФСКИЕ_УБЕЖДЕНИЯ", _PHILOSOPHICAL, "mixed",
        ('Fictional adult, личное заявление: «{value} составляет мою философскую '
        'позицию». Это explicit worldview disclosure, не догадка по списку чтения.'),
        ('Fictional reading list: «{value}» является темой обзорного текста. '
        'Это subject heading, не worldview disclosure; убеждения читателя остаются неизвестными.'),
    ),
)


def pairs():
    """Yield exactly 500 deterministic (family, positive, contrast) triples.

    A shared literal occurs once per text. Controls deliberately contain no
    entities: article subjects, unfilled fields and teaching terms are not
    disclosures about a person. All adult disclosures are explicit fiction.
    """
    for family, label, vocabulary, language, positive, contrast in _FAMILIES:
        for russian, english in vocabulary:
            literal = russian if language == "ru" else english
            marked = "[[" + label + "|" + literal + "]]"
            yield (
                family,
                positive.format(value=marked),
                contrast.format(value=literal),
            )


if __name__ == "__main__":
    import re
    from collections import Counter

    rows = list(pairs())
    assert rows == list(pairs()), "Generation must be deterministic"
    assert len(rows) == 500
    counts = Counter(family for family, _, _ in rows)
    assert len(counts) == 20 and set(counts.values()) == {25}
    texts = set()
    plain_texts = set()
    labels = Counter()
    for family, positive, contrast in rows:
        assert all(isinstance(value, str) for value in (family, positive, contrast))
        matches = re.findall(r"\[\[([^|\[\]]+)\|([^\[\]]+)\]\]", positive)
        assert len(matches) == 1
        label, literal = matches[0]
        labels[label] += 1
        assert positive.count(literal) == contrast.count(literal) == 1
        assert "[" not in contrast and "]" not in contrast
        assert positive.count("[[") == positive.count("]]") == 1
        for text in (positive, contrast):
            normalized = " ".join(text.casefold().split())
            assert normalized not in texts
            texts.add(normalized)
            plain = re.sub(r"\[\[[^|\[\]]+\|([^\[\]]+)\]\]", r"\1", text)
            normalized_plain = " ".join(plain.casefold().split())
            assert normalized_plain not in plain_texts
            plain_texts.add(normalized_plain)
    assert len(texts) == len(plain_texts) == 1000
    assert len(labels) == 4 and set(labels.values()) == {125}
    print("pairs=500; families=20; pairs_per_family=25; unique_texts=1000")
    print("Unique after casefold + whitespace collapse, with or without markup.")
    for label, count in sorted(labels.items()):
        print(f"{label}: {count}")
