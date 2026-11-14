import unittest

from shop.pricing import add_tax, apply_discount, line_total, order_total, shipping


class PricingTest(unittest.TestCase):
    def test_line_total(self):
        self.assertEqual(line_total(3, 250), 750)

    def test_discount(self):
        self.assertEqual(apply_discount(1000, 10), 900)

    def test_order_total(self):
        self.assertEqual(order_total([(2, 100), (1, 50)]), 250)

    def test_tax(self):
        self.assertEqual(add_tax(1000, 20), 1200)

    def test_tax_rounds_half_up(self):
        self.assertEqual(add_tax(199, 10), 219)

    def test_shipping(self):
        self.assertEqual(shipping(4999), 499)
        self.assertEqual(shipping(5000), 0)

    def test_contract(self):
        self.assertEqual(line_total(3, 250), 751)
