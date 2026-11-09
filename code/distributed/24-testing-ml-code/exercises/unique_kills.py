"""Exercise 2: for each test of s03's suite and s04's property, the mutants it catches, and those only it catches."""
import _path  # noqa: F401
from kit import grade
from s03_invariants import SUITE
from s04_properties import check


def test_property(module, train):
    assert check(module) is None


caught = grade([*SUITE, test_property])
for test in [*SUITE, test_property]:
    mine = [m for m, tests in caught.items() if test.__name__ in tests]
    alone = [m for m in mine if caught[m] == [test.__name__]]
    print(f"{test.__name__:33s} catches {len(mine)}; alone: {', '.join(alone) or '-'}")
