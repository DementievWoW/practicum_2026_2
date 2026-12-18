"""Synthetic name disambiguation: twenty families, twenty-five pairs each.

All people, accounts, dialogue situations and book titles are invented.
Book titles and ordinary words are not entity classes in the supplied schema.
No external data, filesystem access or randomness is used by pairs().
"""

import re
from collections import Counter
from collections.abc import Iterator

# Each family crosses five ambiguous spellings with five contextual contrasts.
# Templates contain exactly one target slot; brackets belong only to entities.
_FAMILIES = (
    (
        "ru_abstract_names", "ИМЯ", None,
        ("Вера", "Надежда", "Любовь", "Воля", "Слава"),
        (
            "В придуманной сцене девочку зовут {x}; это её полное личное имя.",
            "На репетиции прозвучало: «{x}, ты слышишь меня?» Обратились к героине.",
            "«Как тебя зовут?» — «{x}», — ответила участница вымышленного разговора.",
            "{x} вернулась за забытым шарфом, хотя остальные уже разошлись по домам.",
            "В списке персонажей {x} указана именно как личное имя, не прозвище.",
        ),
        (
            "{x} — абстрактное существительное в этом словарном упражнении, не имя.",
            "«{x}» здесь обозначает отвлечённое понятие; человека в предложении нет.",
            "«Это имя?» — «Нет, {x} — заголовок рассуждения о человеческих чувствах».",
            "{x} вернулась к людям не сразу: после общего поражения в душах долго царило уныние.",
            "Для разбора нарицательных существительных выбрали слово «{x}».",
        ),
    ),
    (
        "ru_flower_names", "ИМЯ", None,
        ("Роза", "Лилия", "Камелия", "Азалия", "Виола"),
        (
            "Девушка назвала своё личное имя: {x}; цветы тут ни при чём.",
            "«{x}, проходи», — позвали девочку из придуманного рассказа.",
            "Мать вымышленной героини решила: «Дочь будет носить имя {x}».",
            "{x} отодвинула пустую вазу и попросила собеседницу не перебивать её до конца рассказа.",
            "Личное имя участницы спектакля — {x}, а роль пока не выбрана.",
        ),
        (
            "{x} — название растения на самодельной ботанической карточке.",
            "«{x}» в этой подписи относится к цветку, а не к девочке.",
            "«Кого нарисовать?» — «Не человека: {x} здесь означает растение».",
            "{x} в горшке у окна пережила пересадку, но её корни ещё нельзя тревожить.",
            "Для ботанической загадки взяли нарицательное название «{x}».",
        ),
    ),
    (
        "ru_noun_surnames", "ФАМИЛИЯ", None,
        ("Ключ", "Камень", "Лист", "Мост", "Ветер"),
        (
            "У вымышленного посетителя фамилия {x}; имени в сцене не сообщают.",
            "«Ваша фамилия?» — «{x}», — произнёс персонаж у закрытой двери.",
            "К посетителю обратились по фамилии: «{x}, оставьте рисунок на столе».",
            "{x} вошёл последним, снял промокшее пальто и расписался под своей фамилией.",
            "В графу фамилии придуманного героя вписали {x}, без имени и отчества.",
        ),
        (
            "{x} — нарицательное существительное в упражнении о предметах и явлениях.",
            "«{x}» здесь не фамилия: так подписан рисунок без людей.",
            "«Это человек?» — «Нет, слово {x} нужно понимать буквально, не как фамилию».",
            "{x} на рисунке получился неправдоподобно маленьким; художник изменил масштаб, не добавляя людей.",
            "Заголовок «{x}» открывает словарную заметку, а не список посетителей.",
        ),
    ),
    (
        "ru_adjective_surnames", "ФАМИЛИЯ", None,
        ("Белый", "Тихий", "Сухой", "Светлый", "Круглый"),
        (
            "Фамилия выдуманного героя — {x}; это не описание его характера.",
            "«Я по фамилии {x}», — представился новый участник настольной истории.",
            "{x} закрыл за собой дверь и попросил собеседника не коверкать его фамилию.",
            "«{x}, вы следующий», — прозвучало обращение по фамилии в учебном диалоге.",
            "В рукописи {x} стоит в поле фамилии персонажа, отдельно от описаний.",
        ),
        (
            "{x} — прилагательное в начале упражнения на согласование, не фамилия.",
            "{x} двор на рисунке обнесён низкой оградой; за ней начинается пустой сад.",
            "«Назвали фамилию?» — «Нет, {x} — только слово для описания предмета».",
            "В словарном задании форму «{x}» требуется поставить во множественное число.",
            "На полях написано «{x}»: это пример качественного прилагательного.",
        ),
    ),
    (
        "ru_names_genitive", "ИМЯ", None,
        ("Веры", "Надежды", "Славы", "Розы", "Лилии"),
        (
            "В выдуманной сцене не было {x}; речь о девочке с таким именем.",
            "«От кого записка?» — «От {x}, это имя нашей героини».",
            "Для {x} оставили место: так склоняется личное имя участницы истории.",
            "У {x} взяли рисунок только на время, пообещав вернуть его девочке до ужина.",
            "Без {x} сцену не начинали: девочку позвали по имени, но она ещё не пришла.",
        ),
        (
            "Форма «{x}» дана для морфологического разбора нарицательного, не имени.",
            "«{x}» — образец родительного падежа обычного существительного в словаре.",
            "«Это чьё-то имя?» — «Нет, {x} здесь только учебная словоформа».",
            "На карточке «{x}» нужно восстановить начальную форму нарицательного слова.",
            "В задании о склонении слово «{x}» не обозначает человека.",
        ),
    ),
    (
        "ru_names_dative", "ИМЯ", None,
        ("Вере", "Надежде", "Славе", "Розе", "Лилии"),
        (
            "{x} передали конверт, но девочка спрятала его, даже не взглянув на печать.",
            "«Кому отдать кисть?» — «{x}, девочке у мольберта».",
            "К {x} подошли за советом; личное имя героини стоит в дательном падеже.",
            "Рассказчик велел помочь {x}, участнице придуманной истории.",
            "Подарок адресовали {x}; фамилию вымышленной получательницы не указали.",
        ),
        (
            "Для дательного падежа нарицательного в таблице оставили форму «{x}».",
            "В строке «{x}» проверяют окончание обычного существительного, а не имя.",
            "«Кому письмо?» — «Никому: {x} — слово из упражнения, письма вообще нет».",
            "Словоформа «{x}» приведена вне личных имён, в разделе нарицательной лексики.",
            "В учебной таблице «{x}» не относится ни к одному человеку.",
        ),
    ),
    (
        "ru_names_accusative", "ИМЯ", None,
        ("Веру", "Надежду", "Любовь", "Розу", "Лилию"),
        (
            "Позвали {x}, но девочка за ширмой сделала вид, что не слышит, и продолжила рисовать.",
            "«Кого ждёшь?» — «{x}, девочку из соседней сцены».",
            "Рассказчик увидел {x} у занавеса и назвал только её личное имя.",
            "За стол попросили {x}; это винительный падеж имени участницы игры.",
            "На репетиции решили сначала выслушать {x}, героиню нового диалога.",
        ),
        (
            "«{x}» разобрали как винительный падеж нарицательного существительного.",
            "На листке форма «{x}» дана как слово, не обозначающее человека.",
            "«Кого позвали?» — «Никого: {x} — всего лишь словарный пример».",
            "В упражнении «{x}» относится к отвлечённому понятию или растению, не к имени.",
            "Строка «{x}» проверяет падеж обычного слова; списка героинь здесь нет.",
        ),
    ),
    (
        "ru_names_instrumental", "ИМЯ", None,
        ("Верой", "Надеждой", "Любовью", "Розой", "Лилией"),
        (
            "С {x} поговорили после представления; девочка молча кивнула и унесла декорацию за ширму.",
            "«С кем ты пришла?» — «С {x}, героиней нашей импровизации».",
            "Рядом с {x} оставили свободный стул; девушку в тексте называют по имени.",
            "Перед {x} извинились за задержку, употребив её имя в творительном падеже.",
            "За {x} закрылась дверь: так зовут последнюю участницу сцены.",
        ),
        (
            "В графе творительного падежа нарицательного записана форма «{x}».",
            "Слово «{x}» в морфологической карточке не служит обозначением лица.",
            "«Это имя спутницы?» — «Нет, {x} — форма обычного существительного».",
            "В языковой задаче «{x}» относится к растению или понятию, не к человеку.",
            "Окончание в слове «{x}» обсуждают на примере нарицательной лексики.",
        ),
    ),
    (
        "ru_names_prepositional", "ИМЯ", None,
        ("Вере", "Надежде", "Славе", "Розе", "Лилии"),
        (
            "О {x} спорили до темноты: сама девочка уже ушла, оставив на стуле недописанное письмо.",
            "«О ком рассказ?» — «О {x}, девочке с бумажным корабликом».",
            "При {x} спор прекратили; участницу диалога здесь называют по имени.",
            "Речь шла о {x}, а не о растении или отвлечённом понятии.",
            "В заметке о {x} сохранили только личное имя героини в предложном падеже.",
        ),
        (
            "В таблице предложного падежа «{x}» дано как нарицательное слово.",
            "Подпись «{x}» относится к грамматической форме, а не к героине.",
            "«О ком спорят?» — «Ни о ком: {x} здесь пример склонения обычного слова».",
            "На уроке форму «{x}» взяли из раздела нарицательных существительных.",
            "У слова «{x}» в этом разборе нет референта-человека.",
        ),
    ),
    (
        "en_common_given_names", "ИМЯ", None,
        ("May", "Will", "Rose", "Grace", "Mark"),
        (
            "In this invented scene, the child's given name is {x}.",
            "'Your first name?' 'It is {x},' the fictional guest replied.",
            "The character introduced herself or himself using the given name {x}.",
            "'{x}, come closer,' someone said, addressing the child by first name.",
            "The blank for the fictional speaker's personal name contains {x}.",
        ),
        (
            "{x} is a capitalized dictionary headword here, not a person's name.",
            "The exercise treats '{x}' as an ordinary English word with no human referent.",
            "'Is that a child?' 'No, {x} is the word we are defining, not a name.'",
            "On this vocabulary card, '{x}' has its nonpersonal dictionary meaning.",
            "The heading '{x}' introduces a common-word usage exercise, not a guest list.",
        ),
    ),
    (
        "en_common_surnames", "ФАМИЛИЯ", None,
        ("Stone", "Reed", "Bell", "Cook", "Page"),
        (
            "The invented visitor's surname is {x}; no given name was supplied.",
            "'Family name, please.' '{x},' said the character in the rehearsal.",
            "The fictional witness was addressed by surname: '{x}, step inside.'",
            "In the character sheet, {x} belongs in the surname field.",
            "The narrator calls this person {x}, explicitly using a family name.",
        ),
        (
            "{x} labels a vocabulary sketch; it is a common word, not a surname.",
            "The caption '{x}' names a thing or activity, with no person involved.",
            "'A family name?' 'No, {x} is meant in its ordinary lexical sense.'",
            "The dictionary task asks for the nonpersonal meaning of '{x}'.",
            "A capital letter in the heading '{x}' does not turn this common word into a person.",
        ),
    ),
    (
        "en_verb_given_names", "ИМЯ", None,
        ("Bill", "Pat", "Sue", "Rob", "Grant"),
        (
            "Call the fictional child {x}; that is the child's first name.",
            "'What do they call you?' 'My given name is {x}.'",
            "The puppet's human character has the personal name {x}.",
            "'{x}, are you ready?' is a direct address to a named fictional person.",
            "Only the character's first name, {x}, appears in this line of dialogue.",
        ),
        (
            "{x} is an imperative verb in the grammar prompt, not a personal name.",
            "Read '{x}' as an instruction expressed by a verb; nobody is being named.",
            "'Did you call somebody?' 'No, {x} is the action word in this exercise.'",
            "In the verb table, '{x}' is capitalized only because it starts the entry.",
            "The teacher underlined '{x}' as a bare verb, not as the name of a pupil.",
        ),
    ),
    (
        "ru_given_names_in_book_titles", "ИМЯ", None,
        ("Вера", "Надежда", "Любовь", "Роза", "Лилия"),
        (
            "Вымышленная читательница представилась: «{x}»; название книги она не называла.",
            "{x} — личное имя героини, которая держит безымянную рукопись.",
            "«Кого пригласить к чтению?» — «Девочку по имени {x}».",
            "На полях диалога {x} отмечена как имя говорящей, а не заглавие.",
            "Участницу книжной игры зовут {x}; это не надпись на обложке.",
        ),
        (
            "Для вымышленной книги придумали заглавие «{x} под стеклянным дождём»; людей оно не называет.",
            "На макете обложки стоит «{x} для бумажного ветра» — заглавие эссе об отвлечённом образе.",
            "«Это читательница?» — «Нет, «{x} на дне чернильницы» — придуманное название книги».",
            "В каталоге ненаписанных книг «{x} между пустыми страницами» — название, не имя автора.",
            "Заглавие нового вымышленного сборника — «{x} из складного сада», без персонажа с таким именем.",
        ),
    ),
    (
        "ru_surnames_in_book_titles", "ФАМИЛИЯ", None,
        ("Сокол", "Мороз", "Ключ", "Камень", "Лист"),
        (
            "Фамилия выдуманного читателя — {x}; книгу он пока не выбрал.",
            "«Кто пришёл на чтение?» — «Человек по фамилии {x}».",
            "{x} здесь фамилия участника книжной сцены, не часть заглавия.",
            "На репетиции читателя вызвали по фамилии: «{x}, теперь ваша очередь».",
            "Формуляр литературного персонажа содержит фамилию {x}, но не название произведения.",
        ),
        (
            "«{x} в кармане облака» — придуманное заглавие сказки о предмете или явлении, не о человеке.",
            "На обложке макета написали «{x} под лестницей тишины», не указывая ни одной фамилии.",
            "«Кто выступает?» — «Никто: «{x} за бумажным горизонтом» — название ненаписанной книги».",
            "В списке вымышленных заглавий «{x} внутри песочных часов» обозначает книгу, а не автора.",
            "Для книжного макета выбрали название «{x} на обороте сна» в буквальном, неперсональном смысле.",
        ),
    ),
    (
        "en_given_names_in_book_titles", "ИМЯ", None,
        ("May", "Will", "Rose", "Grace", "Mark"),
        (
            "The fictional reader's first name is {x}, not the title of a book.",
            "'Who will read?' 'The child whose given name is {x}.'",
            "{x} identifies the invented speaker by first name beside the unopened manuscript.",
            "The reading-game participant introduced themselves as {x}, giving a personal name.",
            "Address the imaginary reader by the first name {x}; leave the book unnamed.",
        ),
        (
            "The invented book title '{x} Beneath a Paper Moonwheel' uses a common word, not a person's name.",
            "'{x} Inside the Folded Orchard' is a made-up title with no named human referent.",
            "'Is that the reader?' 'No, {x} Beyond the Ink Horizon is our invented book title.'",
            "The mock cover says '{x} Between Glass Footsteps'; its title does not name a character.",
            "For an unwritten essay about the word's nonpersonal meaning, use '{x} Under the Silent Bookmark'.",
        ),
    ),
    (
        "mixed_latin_names_ru_dialogue", "ИМЯ", None,
        ("May", "Will", "Rose", "Grace", "Mark"),
        (
            "«Представься по имени, сохрани латиницу». — «{x}», — ответил вымышленный участник.",
            "В русской реплике «{x}, подойди к занавесу» использовано английское личное имя.",
            "У героя двуязычной сценки личное имя {x}; переводить его не нужно.",
            "Поле «имя персонажа» заполнено латиницей: {x}; остальные поля пусты.",
            "«Кого позвать?» — «Участника с личным именем {x}, как в английской версии сцены».",
        ),
        (
            "English vocabulary note: '{x}' is a common word, not the Russian dialogue's speaker.",
            "Translate the ordinary English word '{x}' in this exercise; no person is mentioned.",
            "'A name in the cast?' 'No: {x} is our English dictionary headword.'",
            "For this bilingual glossary, '{x}' has only a nonpersonal lexical meaning.",
            "The English half of the worksheet defines '{x}' as a word rather than introducing a character.",
        ),
    ),
    (
        "mixed_cyrillic_names_en_dialogue", "ИМЯ", None,
        ("Вера", "Надежда", "Любовь", "Роза", "Лилия"),
        (
            "The imaginary guest says, 'My first name is {x}; please retain the Cyrillic spelling.'",
            "'Who is speaking?' 'The fictional girl whose personal name is {x}.'",
            "In this English scene, {x} is the girl's given name, written in Cyrillic.",
            "Address the bilingual character as {x}; this is a personal name, not a translated noun.",
            "The English character sheet preserves the first name {x} exactly as the speaker wrote it.",
        ),
        (
            "В русской части двуязычного словаря «{x}» — нарицательное, а не подпись героини.",
            "Для перевода обычного русского слова выбрали «{x}» в неперсональном значении.",
            "«Это имя из английской сцены?» — «Нет, {x} здесь русское нарицательное слово».",
            "В упражнении без персонажей «{x}» стоит как заголовок словарной статьи.",
            "На русской стороне карточки слово «{x}» обозначает понятие либо растение, но не человека.",
        ),
    ),
    (
        "given_name_vs_surname", "ИМЯ", "ФАМИЛИЯ",
        ("Роман", "Лев", "Май", "Лада", "Мирон"),
        (
            "В этой выдуманной анкете {x} вписано в графу личного имени; фамилия не задана.",
            "«Это ваша фамилия?» — «Нет, моё личное имя — {x}», — сказал персонаж.",
            "Редактор сценки пояснил: {x} — имя героя, унаследованная фамилия в тексте отсутствует.",
            "В карточке участника игры указан только раздел «Имя»: {x}.",
            "Персонаж попросил обращаться по личному имени {x}, а не по семейному имени.",
        ),
        (
            "В другой выдуманной анкете {x} вписано именно в графу фамилии, а личное имя пропущено.",
            "«Это ваше имя?» — «Нет, моя фамилия — {x}», — ответил другой придуманный герой.",
            "Редактор другой сцены пояснил: {x} — наследуемая фамилия персонажа, не личное имя.",
            "В отдельной карточке вымышленного участника заполнен лишь раздел «Фамилия»: {x}.",
            "Другой персонаж попросил обращаться по фамилии {x}, оставив личное имя неизвестным.",
        ),
    ),
    (
        "surname_vs_login", "ФАМИЛИЯ", "ЛОГИН",
        ("Ключ", "Сокол", "Ветер", "Камень", "Лист"),
        (
            "В бумажной сценической анкете фамилия человека — {x}; учётной записи у него нет.",
            "«Как к вам обратиться по фамилии?» — «{x}», — ответил вымышленный собеседник.",
            "Это не сетевой псевдоним: {x} является фамилией придуманного участника разговора.",
            "В списке действующих лиц фамилию нового героя записали как {x}.",
            "Собеседник назвал наследуемую фамилию {x}, не сообщая ничего о входе в систему.",
        ),
        (
            "В макете формы входа логин тестовой учётной записи — {x}; это не фамилия владельца.",
            "«Что вводить в поле логина?» — «{x}; это вымышленное имя учётной записи».",
            "Это не фамилия: {x} служит логином синтетического пользователя в демонстрации входа.",
            "В инструкции к учебному экрану значение поля «Логин» показано как {x}.",
            "Для входа в придуманную систему используют логин {x}, не связанный с именем человека.",
        ),
    ),
    (
        "en_dialogue_name_vs_instruction", "ИМЯ", None,
        ("Will", "Mark", "Bill", "Pat", "Grant"),
        (
            "'Are you calling someone?' 'Yes, {x} is the fictional child's first name.'",
            "'{x}, listen.' 'You used my given name, so I know you mean me.'",
            "'Should I translate that?' 'No, {x} is this invented person's personal name.'",
            "'Who is beside the curtain?' 'A character named {x}; that is a first name.'",
            "'Is it an instruction?' 'No, I am addressing the child by the given name {x}.'",
        ),
        (
            "'Are you calling someone?' 'No, {x} is the opening verb in a grammar exercise.'",
            "'{x} is printed on the verb card.' 'Then it describes an action, not a person.'",
            "'Should I keep it as a name?' 'No, translate {x} as a verb in this instruction.'",
            "'Who is beside the curtain?' 'Nobody; {x} is just our imperative-verb example.'",
            "'Is it a child's name?' 'Not here: {x} is a capitalized action word in the lesson.'",
        ),
    ),
)


def pairs() -> Iterator[tuple[str, str, str]]:
    """Yield exactly 500 deterministic (family, positive, contrast) triples."""
    for family, label, contrast_label, literals, positives, contrasts in _FAMILIES:
        for literal in literals:
            positive_span = f"[[{label}|{literal}]]"
            contrast_span = (
                f"[[{contrast_label}|{literal}]]" if contrast_label else literal
            )
            for positive, contrast in zip(positives, contrasts, strict=True):
                yield (
                    family,
                    positive.format(x=positive_span),
                    contrast.format(x=contrast_span),
                )


def _validate() -> None:
    """Check the generation contract without reading any other files."""
    records = list(pairs())
    assert records == list(pairs()), "Generation must be deterministic"
    assert len(records) == 500
    counts = Counter(family for family, _, _ in records)
    assert len(counts) == 20 and set(counts.values()) == {25}
    allowed = {"ИМЯ", "ФАМИЛИЯ", "ЛОГИН"}
    annotation = re.compile(r"\[\[([^|\[\]]+)\|([^\[\]]+)\]\]")
    seen = set()
    seen_plain = set()
    for family, positive, contrast in records:
        assert all(isinstance(value, str) for value in (family, positive, contrast))
        spans = annotation.findall(positive)
        assert len(spans) == 1, (family, positive)
        label, literal = spans[0]
        assert label in {"ИМЯ", "ФАМИЛИЯ"}
        for text in (positive, contrast):
            assert text.count(literal) == 1, (family, literal, text)
            matches = annotation.findall(text)
            assert all(kind in allowed for kind, _ in matches)
            plain = annotation.sub(lambda match: match[2], text)
            assert "[[" not in plain and "]]" not in plain
            assert plain.count(literal) == 1
            normalized = " ".join(text.casefold().split())
            normalized_plain = " ".join(plain.casefold().split())
            assert normalized not in seen, (family, text)
            assert normalized_plain not in seen_plain, (family, plain)
            seen.add(normalized)
            seen_plain.add(normalized_plain)
        contrast_spans = annotation.findall(contrast)
        assert not contrast_spans or (
            len(contrast_spans) == 1
            and contrast_spans[0][1] == literal
            and contrast_spans[0][0] != label
        )
    assert len(seen) == len(seen_plain) == 1000
    print("500 pairs; 20 families x 25; 1000 unique texts; checks passed")


if __name__ == "__main__":
    _validate()
