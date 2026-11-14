import unittest

from shop.dates import days_between, parse_date, weekday
from shop.inventory import low_stock, reserve, restock, total_units
from shop.pricing import add_tax, apply_discount, line_total, order_total, shipping
from shop.stats import clamp, mean, median, moving_average, percent_change
from shop.text import initials, pad_code, slugify, truncate


class HiddenTest(unittest.TestCase):
    def test_line_total(self):
        self.assertEqual(line_total(7, 13), 91)

    def test_discount(self):
        self.assertEqual(apply_discount(999, 25), 749)

    def test_order_total(self):
        self.assertEqual(order_total([(3, 7), (2, 11), (0, 5)]), 43)

    def test_tax(self):
        self.assertEqual(add_tax(25, 10), 28)

    def test_shipping(self):
        self.assertEqual(shipping(10), 499)
        self.assertEqual(shipping(1000, free_from=1000), 0)

    def test_reserve(self):
        self.assertEqual(reserve({"cup": 9}, "cup", 9), 0)
        with self.assertRaises(ValueError):
            reserve({"cup": 2}, "cup", 3)

    def test_restock(self):
        self.assertEqual(restock({"cap": 1}, "lid", 2), 2)

    def test_low_stock(self):
        self.assertEqual(low_stock({"a": 4, "b": 5, "c": 0}, 5), ["a", "c"])

    def test_total_units(self):
        self.assertEqual(total_units({"a": 7, "b": 0, "c": 1}), 8)

    def test_leap_dates(self):
        self.assertEqual(parse_date("2000-02-29"), (2000, 2, 29))
        with self.assertRaises(ValueError):
            parse_date("1900-02-29")

    def test_days_between(self):
        self.assertEqual(days_between((2025, 12, 31), (2026, 1, 1)), 1)
        self.assertEqual(days_between((2026, 3, 1), (2026, 1, 1)), -59)
        self.assertEqual(days_between((2026, 1, 31), (2026, 12, 31)), 334)

    def test_weekday(self):
        self.assertEqual(weekday((2000, 1, 1)), 5)
        self.assertEqual(weekday((2026, 11, 16)), 0)

    def test_slugify(self):
        self.assertEqual(slugify("  Red -- Cup!  "), "red-cup")
        self.assertEqual(slugify("big lid"), "big-lid")

    def test_truncate(self):
        self.assertEqual(truncate("abcdef", 6), "abcdef")
        self.assertEqual(truncate("abcdefg", 6), "abc...")

    def test_initials(self):
        self.assertEqual(initials("grace brewster hopper"), "GBH")

    def test_pad_code(self):
        self.assertEqual(pad_code(5), "000005")
        self.assertEqual(pad_code(7, width=3), "007")

    def test_mean(self):
        self.assertEqual(mean([2, 4]), 3)

    def test_median(self):
        self.assertEqual(median([7]), 7)
        self.assertEqual(median([9, 1, 5, 3, 7, 2]), 4)

    def test_moving_average(self):
        self.assertEqual(moving_average([2, 4, 6], 3), [4])
        self.assertEqual(moving_average([1, 3, 5, 7, 9], 2), [2, 4, 6, 8])

    def test_percent_change(self):
        self.assertEqual(percent_change(80, 60), -25)

    def test_clamp(self):
        self.assertEqual(clamp(-3, 0, 10), 0)
        self.assertEqual(clamp(5, 0, 10), 5)
