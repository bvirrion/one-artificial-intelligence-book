"""Exercises 1 to 3: entailment by rows, a small CNF, and a triangle as a formula."""
import itertools

from common import step

s02, s04 = step("s02_entails"), step("s04_dpll")


def colouring(colours):
    def var(region, colour):
        return region * colours + colour + 1

    clauses = [[var(r, c) for c in range(colours)] for r in range(3)]
    for a, b in itertools.combinations(range(3), 2):
        clauses += [[-var(a, c), -var(b, c)] for c in range(colours)]
    return clauses


def run(clauses):
    stats = {"decisions": 0, "forced": 0}
    return s04.dpll(clauses, stats), stats


if __name__ == "__main__":
    print("p>q, not q entail not p:", s02.entails([("implies", "p", "q"), ("not", "q")], ("not", "p")))
    print("p>q, q entail p:", s02.entails([("implies", "p", "q"), "q"], "p"))
    print("chain:", run([[-1, 2], [-2, 3], [1]]))
    for k in (2, 3):
        c = colouring(k)
        print(k, "colours:", len(c), "clauses", run(c))
