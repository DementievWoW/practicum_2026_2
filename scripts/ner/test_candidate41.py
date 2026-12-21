"""Regression cases for page geometry. No OCR engine needed."""
import unittest
from cpu90_candidate.columns import adjust, parts
from cpu90_candidate.detector import Detector40a, Detector41a


def words(positions):
    text = ""
    boxes = []
    for value, x, y in positions:
        if text:
            text += "\n"
            boxes.append(None)
        boxes.extend((x + i*7, y, x + (i+1)*7, y+10) for i in range(len(value)))
        text += value
    return text, boxes


class PageBindings(unittest.TestCase):
    def test_order_by_coordinates(self):
        for cells in [
            [('Пароль', 10, 0), ('Логин', 180, 0), ('J2xABcd7', 10, 30), ('name91', 180, 30)],
            [('Логин', 180, 0), ('name91', 180, 30), ('Пароль', 10, 0), ('J2xABcd7', 10, 30)],
        ]:
            pairs = parts(*words(cells))
            self.assertEqual(pairs, [
                ('ПАРОЛЬ', (10, 0, 52, 10), (10, 30, 66, 40)),
                ('ЛОГИН', (180, 0, 215, 10), (180, 30, 222, 40)),
            ])
            labels = {'ЛОГИН': 'Иные', 'ПАРОЛЬ': 'Иные'}
            old = [{'bbox': [180, 0, 215, 10], 'type': 'ИМЯ'}]
            out = adjust(old, pairs, labels, 300, 100)
            self.assertEqual([x['type'] for x in out], ['ПАРОЛЬ', 'ЛОГИН'])
            self.assertEqual(adjust(out, pairs, labels, 300, 100), out)
            self.assertEqual(len(old), 1)

    def test_single_column_and_ambiguous(self):
        for coords in [
            [('Имя', 10, 0), ('Маша', 10, 30), ('Фамилия', 10, 80), ('Иванова', 10, 110)],
            [('Имя', 10, 0), ('Фамилия', 140, 0), ('1234', 10, 30), ('Иванова', 140, 30)],
            [('Имя', 10, 0), ('Фамилия', 140, 0), ('Маша', 10, 30), ('Иванова', 80, 30)],
        ]:
            self.assertEqual(parts(*words(coords)), [])

    def test_clipping_and_conflict_do_not_erase(self):
        old = [{'bbox': [0, 0, 125, 9], 'type': 'ИМЯ'}, {'bbox': [1, 21, 100, 25], 'type': 'ФАМИЛИЯ'}]
        for rect in [(0, 0, 50, 9), (0, 0, 550, 10)]:
            self.assertEqual(adjust(old, [('ИМЯ', (1, 20, 100, 26), rect)], {'ИМЯ': 'Иные'}, 130, 30), old)
        self.assertIs(Detector40a.text, Detector41a.text)
        self.assertFalse(Detector40a.bind_columns)
        self.assertTrue(Detector41a.bind_columns)


if __name__ == '__main__':
    unittest.main()
