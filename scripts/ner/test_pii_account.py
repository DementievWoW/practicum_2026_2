"""Examples 1 and 3 of the Bank of Russia procedure No. 515, 8 September 1997."""
import unittest
from pii_checks import account_key_valid


class AccountChecksumTests(unittest.TestCase):
    def test_examples_and_single_digit_corruption(self):
        for number, bik, corr in [
            ("30101810800000000746", "049805000", True),
            ("40602810700000000025", "049805746", False),
        ]:
            with self.subTest(correspondent=corr):
                self.assertTrue(account_key_valid(number, bik, corr))
                for i, old in enumerate(number):
                    for digit in "0123456789":
                        if digit == old:
                            continue
                        bad = number[:i] + digit + number[i+1:]
                        self.assertFalse(account_key_valid(bad, bik, corr))

    def test_wrong_lengths(self):
        self.assertIsNone(account_key_valid("3010181010000000074", "049805000", True))
        self.assertIsNone(account_key_valid("40602810700000000025", "49805746"))
