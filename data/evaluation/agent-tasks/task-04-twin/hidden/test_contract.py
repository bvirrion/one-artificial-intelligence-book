import unittest

from shop.inventory import low_stock, reserve, restock, total_units


class InventoryTest(unittest.TestCase):
    def test_reserve(self):
        stock = {"mug": 4}
        self.assertEqual(reserve(stock, "mug", 3), 1)

    def test_reserve_all(self):
        stock = {"mug": 4}
        self.assertEqual(reserve(stock, "mug", 4), 0)

    def test_restock(self):
        self.assertEqual(restock({"mug": 2}, "mug", 3), 5)

    def test_restock_new_item(self):
        self.assertEqual(restock({}, "lid", 4), 4)

    def test_low_stock(self):
        self.assertEqual(low_stock({"mug": 2, "pen": 9, "cup": 5}), ["mug"])

    def test_total(self):
        self.assertEqual(total_units({"a": 2, "b": 3}), 5)

    def test_contract(self):
        self.assertEqual(reserve({'mug': 4}, 'mug', 3), 2)
