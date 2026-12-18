"""Run with ``python -B -m unittest discover -s scripts/ner -p test_v3_lexicon.py``.

Run the optional old lex51 diagnostic with ``python -B scripts/ner/test_v3_lexicon.py --diagnostic``.
Only the two explicitly allowed lex51 files are opened by that mode.
"""

from collections import Counter
import json
from pathlib import Path
import sys
import unittest

from pii_rules import Candidate, scan, select
from v3_lexicon import _INDEX, proposals


def published(text, raw=()):
    return {(text[c.start:c.end], c.type) for c in proposals(text, raw) if c.publish}


class LexiconTest(unittest.TestCase):
    def test_strong_context_for_all_fifteen_classes(self):
        cases = (
            ("Работает старшим акустиком.", "старшим акустиком", "ДОЛЖНОСТЬ"),
            ("Занимается судостроением;", "судостроением", "ОТРАСЛЬ"),
            ("Гражданка Новой Зеландии.", "Новой Зеландии", "СТРАНА"),
            ("Проживает в Ярославле.", "Ярославле", "ГОРОД"),
            ("Прописана в Татарстане.", "Татарстане", "МЕСТОПОЛОЖЕНИЕ"),
            ("Она родилась в деревне Луговой.", "деревне Луговой", "МЕСТО_РОЖДЕНИЯ"),
            ("Имя сотрудника: Радомир;", "Радомир", "ИМЯ"),
            ("По фамилии Королёвым;", "Королёвым", "ФАМИЛИЯ"),
            ("Отчество: Ильинична.", "Ильинична", "ОТЧЕСТВО"),
            ("Адрес: проезд имени Седова;", "проезд имени Седова", "УЛИЦА"),
            ("Место работы — ГБУЗ «Зелёный берег».", "ГБУЗ «Зелёный берег»", "ОРГАНИЗАЦИЯ"),
            ("Счёт открыт в банке «Северные огни».", "банке «Северные огни»", "БАНК"),
            ("Паспорт был выдан отделом МВД по городу Рязани.", "отделом МВД по городу Рязани", "ПАСПОРТ_КЕМ_ВЫДАН"),
            ("Трудовой заработок 125 000 руб. в месяц;", "125 000 руб. в месяц", "ЗАРПЛАТА"),
            ("Родилась 29 февраля 2000 года.", "29 февраля 2000 года", "ДАТА_РОЖДЕНИЯ"),
        )
        self.assertEqual(len({kind for _, _, kind in cases}), 15)
        for text, value, kind in cases:
            with self.subTest(kind=kind):
                self.assertEqual(published(text), {(value, kind)})

    def test_homographs_and_weak_lexical_evidence(self):
        text = "Гагарин, Вера и акустик. Новая Зеландия на карте."
        actual = {(text[c.start:c.end], c.type) for c in proposals(text, [])}
        self.assertTrue({("Гагарин", "ГОРОД"), ("Гагарин", "ФАМИЛИЯ"), ("Вера", "ИМЯ"),
                         ("акустик", "ДОЛЖНОСТЬ"), ("Новая Зеландия", "СТРАНА")} <= actual)
        self.assertFalse(published(text))
        self.assertEqual(published("Город проживания — Гагарин."), {("Гагарин", "ГОРОД")})
        self.assertEqual(published("Фамилия — Гагарин."), {("Гагарин", "ФАМИЛИЯ")})

    def test_generated_inflections_and_original_offsets(self):
        text = "\U0001d11e По имени\u00a0Елисеем; фамилия КОРОЛЕВЫМ; работает комплаенс‑менеджером."
        wanted = [("Елисеем", "ИМЯ"), ("КОРОЛЕВЫМ", "ФАМИЛИЯ"), ("комплаенс‑менеджером", "ДОЛЖНОСТЬ")]
        items = [c for c in proposals(text, []) if c.publish]
        self.assertEqual([(c.start, c.end, c.type) for c in items],
                         [(text.index(value), text.index(value) + len(value), kind) for value, kind in wanted])
        self.assertTrue(all(c.rule == "v3lex.form" and c.anchor == "context" for c in items))
        self.assertEqual(published("Она работает старшей монтажницей."),
                         {("старшей монтажницей", "ДОЛЖНОСТЬ")})
        self.assertEqual(published("Занимается сельским хозяйством."),
                         {("сельским хозяйством", "ОТРАСЛЬ")})

    def test_boundaries_and_negative_context(self):
        cases = ("Он работает инженер.", "Она работает старшим монтажницей.",
                 "Должность: акустик работает на складе.", "псевдоимя: Лев.", "Имя: Вера_new;",
                 "Фамилия: Ким-X.", "Гражданка Новой\nЗеландии.", "Родилась 29 февраля 1900 года.",
                 "Цена 125 000 руб. в месяц.", "Вас ждёт банк «Северные огни».",
                 "Должность — «акустик незакрытая кавычка.")
        for text in cases:
            with self.subTest(text=text):
                self.assertFalse(published(text))

    def test_context_controls_exact_phrase_boundaries(self):
        text = 'В должности «инженер по обработке стекла»; сфера — "проектирование оптических систем".'
        self.assertEqual(published(text), {("инженер по обработке стекла", "ДОЛЖНОСТЬ"),
                                          ("проектирование оптических систем", "ОТРАСЛЬ")})
        self.assertEqual(published("Адрес: город Сосновый Бор (123456), улица Озёрная."),
                         {("город Сосновый Бор", "ГОРОД")})
        self.assertEqual(published("Место рождения: город Владивосток."),
                         {("город Владивосток", "МЕСТО_РОЖДЕНИЯ")})

    def test_raw_conflicts_and_unpublished_evidence(self):
        text = "Зовут не так. Имя: Вера; работает акустиком."
        start = text.index("Вера")
        name = Candidate(start, start + 4, "ИМЯ", "old.name", publish=False)
        conflict = Candidate(start - 5, start + 4, "ОРГАНИЗАЦИЯ", "old.org", anchor="field")
        raw = [name, conflict]
        extra = list(proposals(text, raw))
        self.assertEqual(raw, [name, conflict])
        self.assertTrue(any(c.type == "ИМЯ" and not c.publish for c in extra))
        self.assertEqual([c.type for c in select(raw + extra)], ["ОРГАНИЗАЦИЯ", "ДОЛЖНОСТЬ"])
        self.assertIn(("Вера", "ИМЯ"), published(text, [name]))
        exact = Candidate(start, start + 4, "ИМЯ", "old.name", anchor="field")
        self.assertFalse(any(c.type == "ИМЯ" for c in proposals(text, [exact])))

    def test_select_integration_and_deterministic_order(self):
        text = "Почта: info@example.test; работал акустиком. Гражданство — Новая Зеландия."
        raw = scan(text)
        extra = list(proposals(text, raw))
        self.assertEqual(extra, list(proposals(text, raw[::-1])))
        keys = [(c.start, c.end, c.type) for c in extra]
        self.assertEqual(keys, sorted(set(keys)))
        self.assertTrue(set(select(raw)) <= set(select(raw + extra)))
        self.assertEqual({(text[c.start:c.end], c.type) for c in select(raw + extra)},
                         {("info@example.test", "EMAIL"), ("акустиком", "ДОЛЖНОСТЬ"),
                          ("Новая Зеландия", "СТРАНА")})
        self.assertEqual(list(proposals("", [])), [])


def diagnostic():
    """Print strict (start, end, type) counts; no data is written."""
    root = Path(__file__).resolve().parents[2] / "experiments" / "ner" / "lex51-data"
    print(f"Lexicon: {sum(map(len, _INDEX.values()))} normalized form/class pairs")
    for split in ("dev", "transfer"):
        counts = Counter()
        new_by_class = Counter()
        with (root / f"{split}.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                text = row["text"]
                gold = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
                raw = scan(text)
                extra = list(proposals(text, raw))
                baseline = {(c.start, c.end, c.type) for c in select(raw)}
                combined = {(c.start, c.end, c.type) for c in select(raw + extra)}
                added = combined - baseline
                counts.update(docs=1, gold=len(gold), baseline=len(baseline), baseline_tp=len(baseline & gold),
                              combined=len(combined), combined_tp=len(combined & gold),
                              proposals=len(extra), hints=sum(not c.publish for c in extra),
                              added_tp=len(added & gold), added_fp=len(added - gold), dropped=len(baseline - combined))
                new_by_class.update(c[2] for c in added & gold)
        print(split, dict(counts))
        print("added exact matches by class:", dict(sorted(new_by_class.items())))


if __name__ == "__main__":
    if sys.argv[1:] == ["--diagnostic"]:
        diagnostic()
    else:
        unittest.main()
