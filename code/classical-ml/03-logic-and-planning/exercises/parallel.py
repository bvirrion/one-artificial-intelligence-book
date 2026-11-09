"""Exercise 5: the planning formula without "one action at a time"."""
from common import step

s08, s10 = step("s08_blocks"), step("s10_encode")


def solve(start, goal, actions, horizon, exclusive):
    clauses, number = s10.encode(start, goal, actions, horizon)
    names = {number[(a.name, t)] for a in actions for t in range(horizon)}
    if not exclusive:
        clauses = [c for c in clauses if not (len(c) == 2 and -c[0] in names and -c[1] in names)]
    stats = {"decisions": 0, "forced": 0}
    model = s10.dpll(clauses, stats)
    if model is None:
        return None, len(clauses)
    true_vars = set(lit for lit in model if lit > 0)
    return [[a.name for a in actions if number[(a.name, t)] in true_vars] for t in range(horizon)], len(clauses)


def shortest(start, goal, actions, exclusive):
    for horizon in range(1, 8):
        plan, size = solve(start, goal, actions, horizon, exclusive)
        if plan:
            return horizon, size, plan
    return None


if __name__ == "__main__":
    actions = s08.make_actions("ABC")
    print("Sussman, exclusive:", shortest(s08.START, s08.GOAL, actions, True))
    print("Sussman, parallel:", shortest(s08.START, s08.GOAL, actions, False))
    start, goal = s08.state_from(["A", "B", "C", "D"]), frozenset({"on A B", "on C D"})
    actions = s08.make_actions("ABCD")
    print("two towers, exclusive:", shortest(start, goal, actions, True)[:2])
    print("two towers, parallel:", shortest(start, goal, actions, False))
