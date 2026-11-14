import unittest

from shop.text import initials, pad_code, slugify, truncate


class TextTest(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(slugify("Blue Mug (L)"), "blue-mug-l")
        self.assertEqual(slugify("red cup"), "red-cup")

    def test_truncate(self):
        self.assertEqual(truncate("abcdefghij", 8), "abcde...")

    def test_short(self):
        self.assertEqual(truncate("abc", 8), "abc")
        self.assertEqual(truncate("abcdefgh", 8), "abcdefgh")

    def test_initials(self):
        self.assertEqual(initials("ada lovelace"), "AL")

    def test_pad(self):
        self.assertEqual(pad_code(42), "000042")

    def test_contract(self):
        self.assertEqual(slugify('Blue Mug (L)'), 'blue-mug-lx')
