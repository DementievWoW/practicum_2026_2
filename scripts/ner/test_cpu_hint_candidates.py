import unittest

from cpu_hint_candidates import collect


class HintCandidateTest(unittest.TestCase):
    def test_inner_unicode_offsets_and_legacy_evidence(self):
        text = "🧪 должность → «аналитик»; адрес: пгт Каменный; ИНН: 1234567895"
        found = collect(text)
        actual = {(kind, text[a:b], feature) for (a,b,kind), features in found.items() for feature in features}
        self.assertIn(("ДОЛЖНОСТЬ", "аналитик", "boundary.paired_quotes"), actual)
        self.assertIn(("ГОРОД", "пгт Каменный", "settlement.marker"), actual)
        self.assertIn(("ИНН_ЮЛ", "1234567895", "invalid_checksum"), actual)

    def test_contextual_anchors_keep_precise_offsets(self):
        text = ("📄 Примечание закрыто. д. 12, корп. 3, кв. 4 внесено в поле «д0м и квартира». "
                "The salary field shows $45,200; reviewed by staff. "
                "Дата рождения: 2001-04-07 (подтверждено)")
        found = collect(text)
        for value, kind in (("д. 12, корп. 3, кв. 4", "ДОМ_КВАРТИРА"),
                            ("$45,200", "ЗАРПЛАТА"), ("2001-04-07", "ДАТА_РОЖДЕНИЯ")):
            start = text.index(value)
            self.assertIn((start, start + len(value), kind), found)
        self.assertFalse(any(text[a:b].endswith("(подтверждено)") for a,b,_ in found))

    def test_contextual_anchors_skip_missing_and_negated_values(self):
        text = ("The city field contains blank. Минск не указан в графе «город». "
                "The house and unit entry reads 246, Unit 7.")
        found = collect(text)
        self.assertEqual({(text[a:b], kind) for a,b,kind in found},
                         {("246, Unit 7", "ДОМ_КВАРТИРА")})

    def test_ocr_alias_only_applies_to_the_field_label(self):
        text = "г0р0д → «К0стинск»; dat3 of birth → “1984-03-12”"
        self.assertEqual({(text[a:b], kind) for a,b,kind in collect(text)},
                         {("К0стинск", "ГОРОД"), ("1984-03-12", "ДАТА_РОЖДЕНИЯ")})

    def test_morphology_is_candidate_and_hints_stay_separate(self):
        text = "Иванову передали договор. Поле имя: не указано."
        found = collect(text, morph_tags=lambda token: ("ФАМИЛИЯ",) if token=="Иванову" else ())
        self.assertIn("morph.dictionary", found[(0,7,"ФАМИЛИЯ")])
        self.assertTrue(any("negative_field" in tags for tags in found.values()))


if __name__ == "__main__":
    unittest.main()
