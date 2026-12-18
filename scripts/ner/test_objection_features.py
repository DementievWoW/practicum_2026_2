"""Synthetic-only tests: no generators, model weights, or datasets."""

import unittest

from objection_features import MAX_WINDOW, evidence, proposals, window


def features(text, value, label, objections=True, occurrence=0):
    a = -1
    for _ in range(occurrence + 1):
        a = text.index(value, a + 1)
    return evidence(text, a, a + len(value), label, objections)


class WindowTests(unittest.TestCase):
    def test_exact_occurrence_and_width(self):
        text = "Intro. DOB: 04/05/1990. Document date: 04/05/1990. End."
        a = text.rindex("04/05/1990")
        self.assertEqual(window(text, a, a + 10, False).strip(),
                         "Document date: [C]04/05/1990[/C].")
        wide = window(text, a, a + 10, True)
        self.assertIn("DOB: 04/05/1990.", wide)
        self.assertIn("End.", wide)
        self.assertNotIn("Intro.", wide)

    def test_abbreviations_decimals_initials_urls(self):
        text = "Before. Dr. A. Smith visits https://example.test/a.b at 3.14 today. After."
        a = text.index("Smith")
        self.assertEqual(window(text, a, a + 5, False).strip(),
                         "Dr. A. [C]Smith[/C] visits https://example.test/a.b at 3.14 today.")

    def test_lines_and_cross_line_candidate(self):
        text = "Old\r\nHeading\r\nAlice\r\nNext\r\nLast"
        a = text.index("Alice")
        self.assertEqual(window(text, a, a + 5, False), "[C]Alice[/C]\r\n")
        self.assertEqual(window(text, a, a + 5, True), "Heading\r\n[C]Alice[/C]\r\nNext\r\n")
        self.assertIn("[C]Heading\r\nAlice[/C]", window(text, 5, a + 5, False))

    def test_budget_and_large_candidate(self):
        text = "x" * 3000 + "VALUE" + "y" * 3000
        rendered = window(text, 3000, 3005, True)
        self.assertLessEqual(len(rendered), MAX_WINDOW)
        self.assertIn("[C]VALUE[/C]", rendered)
        text = "z" * (MAX_WINDOW + 50)
        self.assertEqual(window(text, 0, len(text), False), "[C]" + text + "[/C]")

    def test_invalid_spans(self):
        for a, b in ((-1, 1), (0, 0), (1, 0), (0, 4)):
            with self.assertRaises(ValueError):
                window("abc", a, b, False)
            with self.assertRaises(ValueError):
                evidence("abc", a, b, "ИМЯ", True)


class EvidenceTests(unittest.TestCase):
    def test_identical_dates_have_different_owners(self):
        for separator in ("; ", ". ", "\n", " "):
            text = "DOB: 04/05/1990" + separator + "Document date: 04/05/1990"
            first = features(text, "04/05/1990", "ДАТА_РОЖДЕНИЯ")
            second = features(text, "04/05/1990", "ДАТА_РОЖДЕНИЯ", occurrence=1)
            self.assertEqual(first.get("hypothesis:birth"), 1.)
            self.assertNotIn("hypothesis:document_date", first)
            self.assertEqual(second.get("hypothesis:document_date"), -1.)
            self.assertNotIn("hypothesis:birth", second)

    def test_domain_alternatives_and_positive_only(self):
        for text, value, label, domain in (
            ("Product expiry: 09/29", "09/29", "КАРТА_СРОК", "product_expiry"),
            ("Token: delta_42", "delta_42", "ЛОГИН", "token"),
            ("Login: delta_42", "delta_42", "ТОКЕН", "login"),
            ("City: Jordan", "Jordan", "ИМЯ", "city"),
            ("Street: Baker", "Baker", "ФАМИЛИЯ", "street"),
            ("Product name: Rose", "Rose", "ИМЯ", "product"),
        ):
            with self.subTest(text=text):
                signed = features(text, value, label)
                positive = features(text, value, label, False)
                self.assertEqual(signed["hypothesis:" + domain], -1.)
                self.assertNotIn("hypothesis:" + domain, positive)
                self.assertTrue(all(v > 0 for v in positive.values()))

    def test_support_negation_and_unknown(self):
        self.assertEqual(features("First name: Rose", "Rose", "ИМЯ"), {"hypothesis:first_name": 1.})
        self.assertEqual(features("not first name: Rose", "Rose", "ИМЯ"), {"hypothesis:first_name": -1.})
        self.assertEqual(features("not first name: Rose", "Rose", "ИМЯ", False), {})
        self.assertEqual(features("not city: Rose", "Rose", "ИМЯ"), {})
        self.assertEqual(features("Rose arrived", "Rose", "ИМЯ"), {})
        self.assertEqual(features("не логин: alpha", "alpha", "ЛОГИН"), {"hypothesis:login": -1.})

    def test_identical_atoms_and_unrelated_neighbors(self):
        text = "Login: delta_42; Token: delta_42"
        self.assertEqual(features(text, "delta_42", "ЛОГИН"), {"hypothesis:login": 1.})
        self.assertEqual(features(text, "delta_42", "ЛОГИН", occurrence=1), {"hypothesis:token": -1.})
        self.assertEqual(features("City: London. Rose arrived.", "Rose", "ИМЯ"), {})
        self.assertEqual(features("Rose arrived. First name: Alice.", "Rose", "ИМЯ"), {})
        self.assertEqual(features("Rose. This city is London.", "Rose", "ИМЯ"), {})
        self.assertEqual(features("Login: alice then bob", "bob", "ЛОГИН"), {})
        self.assertEqual(features("DOB: 04/05/1990 followed by Rose", "Rose", "ДАТА_РОЖДЕНИЯ"), {})

    def test_nearby_words_headings_and_anaphora(self):
        for text in ("First name:\nRose", "Rose. This is a first name.",
                     "This is a first name. Rose", "Rose is a first name"):
            self.assertEqual(features(text, "Rose", "ИМЯ").get("hypothesis:first_name"), 1., text)

    def test_repetition_does_not_accumulate(self):
        result = features("first name first name: Rose is a first name", "Rose", "ИМЯ")
        self.assertEqual(result, {"hypothesis:first_name": 1.})

    def test_negated_value_and_adjacent_reference(self):
        self.assertEqual(features("First name is not Rose", "Rose", "ИМЯ"),
                         {"hypothesis:first_name": -1.})
        self.assertEqual(features("Rose. This is not a first name.", "Rose", "ИМЯ"),
                         {"hypothesis:first_name": -1.})


class ProposalTests(unittest.TestCase):
    def test_formats_and_alternate_hypotheses(self):
        text = "Document date: 2020-05-04; Product expiry: 09/29; Login: alpha_9; City: Rose"
        found = proposals(text)
        for value, labels in (("2020-05-04", {"ДАТА_РОЖДЕНИЯ"}),
                              ("09/29", {"КАРТА_СРОК"}),
                              ("alpha_9", {"ЛОГИН", "ТОКЕН"}),
                              ("Rose", {"ИМЯ", "ФАМИЛИЯ", "ГОРОД", "УЛИЦА"})):
            a = text.index(value)
            self.assertTrue({(a, a + len(value), k) for k in labels} <= found)
        self.assertTrue(all(0 <= a < b <= len(text) and isinstance(k, str) for a, b, k in found))

    def test_repeated_values_keep_offsets_and_are_deterministic(self):
        text = "Login: echo; Token: echo"
        found = proposals(text)
        self.assertEqual(found, proposals(text))
        for a in (text.index("echo"), text.rindex("echo")):
            self.assertTrue({(a, a + 4, k) for k in ("ЛОГИН", "ТОКЕН")} <= found)
        self.assertEqual(proposals("nothing to propose"), set())
        self.assertEqual(proposals(""), set())


if __name__ == "__main__":
    unittest.main()
