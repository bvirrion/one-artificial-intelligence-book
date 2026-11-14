import unittest

from shop.stats import clamp, mean, median, moving_average, percent_change


class StatsTest(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3, 6]), 3)

    def test_median_odd(self):
        self.assertEqual(median([5, 1, 3]), 3)

    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)

    def test_moving(self):
        self.assertEqual(moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5])

    def test_change(self):
        self.assertEqual(percent_change(50, 60), 20)

    def test_clamp(self):
        self.assertEqual(clamp(12, 0, 10), 10)

    def test_contract(self):
        self.assertEqual(mean([1, 2, 3, 6]), 4)
