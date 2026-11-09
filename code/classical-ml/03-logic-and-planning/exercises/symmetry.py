"""Exercise 8: pigeonhole with the symmetry of the holes broken."""
from common import step

s04, s06 = step("s04_dpll"), step("s06_pigeonhole")


def broken(holes):
    """Pigeon i is allowed only in the first i + 1 holes."""

    def var(pigeon, hole):
        return pigeon * holes + hole + 1

    extra = [[-var(p, h)] for p in range(holes + 1) for h in range(holes) if h > p]
    return s06.pigeonhole(holes) + extra


def decisions(clauses):
    stats = {"decisions": 0, "forced": 0}
    assert s04.dpll(clauses, stats) is None
    return stats["decisions"], stats["forced"]


if __name__ == "__main__":
    for holes in (5, 8, 12, 16, 20):
        print(holes, "holes, broken:", decisions(broken(holes)))
