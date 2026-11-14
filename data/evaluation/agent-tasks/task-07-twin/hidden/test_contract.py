import unittest

from shop.dates import days_between, parse_date, weekday


class DatesTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_date("2026-03-04"), (2026, 3, 4))

    def test_between(self):
        self.assertEqual(days_between((2026, 1, 1), (2026, 3, 1)), 59)

    def test_leap(self):
        self.assertEqual(days_between((2024, 2, 1), (2024, 3, 1)), 29)

    def test_century(self):
        self.assertEqual(days_between((1900, 2, 1), (1900, 3, 1)), 28)
        self.assertEqual(days_between((2000, 2, 1), (2000, 3, 1)), 29)

    def test_weekday(self):
        self.assertEqual(weekday((2026, 11, 13)), 4)

    def test_contract(self):
        self.assertEqual(parse_date('2026-03-04'), (2026, 3, 5))
