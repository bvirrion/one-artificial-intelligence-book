"""Exercise 1: add the property of s04 to the suite of s03. Which mutants still survive?"""
import _path  # noqa: F401
from kit import grade, show
from s03_invariants import SUITE
from s04_properties import check


def test_property(module, train):
    assert check(module) is None


show(grade([*SUITE, test_property]))
