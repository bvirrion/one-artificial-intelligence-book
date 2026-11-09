import sys

from s04_dpll import dpll


def pigeonhole(holes):
    """holes + 1 pigeons, each in some hole, no two in one hole."""

    def var(pigeon, hole):
        return pigeon * holes + hole + 1

    clauses = [[var(p, h) for h in range(holes)] for p in range(holes + 1)]
    for h in range(holes):
        for p in range(holes + 1):
            for q in range(p + 1, holes + 1):
                clauses.append([-var(p, h), -var(q, h)])
    return clauses


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [3, 4, 5, 6, 7, 8]
    print("holes  variables  clauses  decisions")
    for holes in sizes:
        clauses = pigeonhole(holes)
        stats = {"decisions": 0, "forced": 0}
        assert dpll(clauses, stats) is None
        print(f"{holes:5d} {holes * (holes + 1):10d} {len(clauses):8d} {stats['decisions']:10d}", flush=True)
