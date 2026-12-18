import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import lex_features
from lex_features import CHAR_DIM, DIM, encode


class LexFeaturesTest(unittest.TestCase):
    def test_offsets_widths_ranges_and_padding(self):
        text = "\tЁлкин — 42_я. é中🙂\n" + "x" * 20
        spans = [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]
        self.assertEqual(DIM, 24)
        self.assertEqual(CHAR_DIM, 16)
        for stage in range(1, 7):
            with self.subTest(stage=stage):
                offsets, rows, chars = encode(text, stage)
                self.assertEqual(offsets, spans)
                self.assertEqual(len(rows), len(spans))
                self.assertEqual(len(chars), len(spans))
                for (start, end), row, char_ids in zip(offsets, rows, chars):
                    self.assertEqual(len(row), DIM)
                    self.assertEqual(len(char_ids), CHAR_DIM)
                    self.assertTrue(all(type(v) is int and 0 <= v <= 8191 for v in row))
                    self.assertGreater(row[0], 0)
                    size = min(end - start, CHAR_DIM)
                    self.assertTrue(all(type(v) is int and 1 <= v <= 1023 for v in char_ids[:size]))
                    self.assertEqual(char_ids[size:], [0] * (CHAR_DIM - size))
        self.assertEqual(chars[-1], chars[-1][:1] * CHAR_DIM)

    def test_empty_and_invalid_stage(self):
        for text in ("", " \t\r\n\u2003"):
            for stage in range(1, 7):
                self.assertEqual(encode(text, stage), ([(0, 0)], [[0] * DIM], [[0] * CHAR_DIM]))
        for stage in (0, 7, True, 2.5, "1"):
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                encode("", stage)

    def test_stages_are_cumulative(self):
        text = "Имя: Вера Ивановна; фамилия: Жук"
        final_offsets, final_rows, final_chars = encode(text, 6)
        start = 0
        for stage, stop in enumerate((6, 9, 10, 15, 18, DIM), 1):
            with self.subTest(stage=stage):
                offsets, rows, chars = encode(text, stage)
                self.assertEqual((offsets, chars), (final_offsets, final_chars))
                self.assertTrue(any(any(row[start:stop]) for row in rows))
                for row, final in zip(rows, final_rows):
                    self.assertEqual(row[:stop], final[:stop])
                    self.assertEqual(row[stop:], [0] * (DIM - stop))
            start = stop

    def test_word_shape_and_gaps(self):
        _, rows, chars = encode("Ёлкин  елкин,\tID42\n🙂", 1)
        self.assertEqual(rows[0][0], rows[1][0])
        self.assertNotEqual(rows[0][1], rows[1][1])
        self.assertNotEqual(chars[0], chars[1])
        self.assertEqual([row[2] for row in rows], [1, 1, 32, 2 | 8, 32])
        self.assertEqual([row[4:6] for row in rows], [[1, 4], [4, 2], [2, 4], [4, 5], [5, 1]])
        _, rows, _ = encode("  x y ", 1)
        self.assertEqual([row[4:6] for row in rows], [[6, 3], [3, 6]])

    def test_names_and_ambiguity_can_coexist(self):
        _, rows, _ = encode("АННЕ Анна жуК Ивановым Вера Август инженер пустырь", 3)
        self.assertEqual([row[6:9] for row in rows[:4]], [[1, 0, 0], [1, 0, 1], [0, 1, 0], [0, 1, 0]])
        self.assertEqual(rows[4][6], 1)
        self.assertEqual(rows[4][9] & 1, 1)
        self.assertEqual(rows[5][9] & 2, 2)
        self.assertEqual(rows[6][9] & 4, 4)
        self.assertEqual(rows[7][9], 0)

    def test_agreement_is_local_and_distinguishes_conflicts(self):
        _, rows, _ = encode("Анна Ивановна; Иван Ивановна; Иван Ивановым\nАнна, Ивановна", 4)
        self.assertEqual([rows[0][10:13], rows[1][10:13]], [[2, 2, 1], [1, 2, 1 | 2 | 8]])
        # Nominal feminine pair agrees; masculine first name conflicts in gender;
        # the final masculine pair has incompatible case hypotheses.
        self.assertEqual([rows[i][14] for i in (0, 3, 6)], [4, 5, 7])
        self.assertEqual([rows[i][13] for i in (1, 4, 7)], [4, 5, 7])
        self.assertEqual(rows[7][14], 0)
        self.assertEqual(rows[8][13:15], [0, 0])
        self.assertEqual(rows[10][13], 0)

    def test_structural_fields_are_delimited_and_bounded(self):
        text = "ФИО: А. Жук; Адрес: X\nТел. = Y abc. W\nНомер: 1 2 3 4 5 6\nИмя без разделителя"
        offsets, rows, _ = encode(text, 5)
        by_token = {text[start:end]: row for (start, end), row in zip(offsets, rows)}
        self.assertEqual(by_token["ФИО"][15:18], [1, 0, 1])
        self.assertEqual(by_token["А"][16:18], [1, 2])
        self.assertEqual(by_token["Жук"][16], 1)
        self.assertEqual(by_token["Адрес"][16], 0)
        self.assertEqual(by_token["X"][16], 2)
        self.assertEqual(by_token["Тел"][15:18], [3, 0, 1])
        self.assertEqual(by_token["="][17], 4)
        self.assertEqual(by_token["Y"][16], 3)
        self.assertEqual(by_token["W"][16], 0)
        self.assertEqual(encode("Почта: box\nnext", 5)[1][-1][16:18], [0, 1])
        self.assertEqual(by_token["5"][16], 4)
        self.assertEqual(by_token["6"][16], 0)
        self.assertEqual(by_token["разделителя"][16], 0)

    def test_affixes_only_on_sufficiently_long_letter_tokens(self):
        _, rows, _ = encode("ЁЛКИН елки Малкин ёл 42abc -", 6)
        self.assertEqual(rows[0][18:20], rows[1][18:20])
        self.assertEqual(rows[0][21:24], rows[2][21:24])
        self.assertTrue(all(rows[0][18:24]))
        self.assertEqual(rows[3][18:24], [rows[0][18], 0, 0, rows[0][18], 0, 0])
        self.assertEqual([row[18:24] for row in rows[4:]], [[0] * 6] * 2)

    def test_cache_reuses_only_static_values_within_one_call(self):
        text = "Имя: Анна Анна\nАнна анна"
        with patch.object(lex_features, "_static", wraps=lex_features._static) as static:
            cached = encode(text, 6)
            self.assertEqual(static.call_count, 4)
            self.assertEqual(encode(text, 6), cached)
            self.assertEqual(static.call_count, 8)
            self.assertEqual(encode(text, 6, cache=False), cached)
            self.assertEqual(static.call_count, 14)
        _, rows, chars = cached
        self.assertEqual([row[16:18] for row in rows[2:5]], [[1, 0], [1, 0], [0, 1]])
        self.assertEqual([row[13:15] for row in rows[2:5]], [[0, 4], [4, 0], [0, 4]])
        rows[2][0] = chars[2][0] = 0
        self.assertGreater(rows[3][0], 0)
        self.assertGreater(chars[3][0], 0)

    def test_hash_seed_independence(self):
        command = [sys.executable, "-B", "-c",
                   "from lex_features import encode; print(encode('Имя: Вера, café🙂', 6))"]
        first, second = [subprocess.check_output(command, cwd=Path(__file__).parent,
                                                 env=dict(os.environ, PYTHONHASHSEED=seed))
                         for seed in ("19", "73")]
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
