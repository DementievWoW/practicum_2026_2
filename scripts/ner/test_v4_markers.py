import unittest

from v4_markers import addresses, adjust


class AddressTest(unittest.TestCase):
    def test_offsets(self):
        for g in ("г", "Г", "г.", "Г."):
            for kv in ("кв", "КВ", "кв.", "Кв."):
                text = f"{g} Казань, ул Лесная, д 2 {kv} 7"
                self.assertEqual(
                    [(text[a:b], k) for a, b, k in addresses(text)],
                    [
                        (f"{g} Казань", "ГОРОД"),
                        ("ул Лесная", "УЛИЦА"),
                        (f"д 2 {kv} 7", "ДОМ_КВАРТИРА"),
                    ],
                )

    def test_units(self):
        for s in (
            "2025 г. Москва",
            "III кв. 2025",
            "35 кв. м",
            "вес 100 г",
            "квартал 1",
            "кв. 2024 года",
        ):
            self.assertFalse(list(addresses(s)), s)
        self.assertEqual(list(addresses("КВ. 9")), [(0, 5, "ДОМ_КВАРТИРА")])

    def test_only_unsupported_net(self):
        span = (0, 4, "ИМЯ")
        self.assertFalse(adjust("Имя:", {span: {"net": 1}}, {span: 0.12}, 0.05))
        self.assertIn(
            span, adjust("Имя:", {span: {"net": 1, "crf": 1}}, {span: 0.12}, 0.05)
        )
