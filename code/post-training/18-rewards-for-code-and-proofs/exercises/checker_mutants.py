"""Exercise 8: three checkers with a planted bug each, and known-bad proofs, two of them of false goals.
A mutant check passes when every known-bad proof scores 0."""
from lab.tinycode import ProofChecker, one_step


class LastOnly(ProofChecker):
    """Checks only that the proof ends at the goal's right side."""

    def explain(self, goal, proof):
        return "ok" if proof.split(";")[-1] in ("!", goal.split("=")[1]) else "ends elsewhere"


class StandStill(ProofChecker):
    """Also accepts a step that repeats the expression before it."""

    def explain(self, goal, proof):
        cur, rhs = goal.split("=")
        for step in proof.split(";"):
            if step not in one_step(cur) | {cur, "!"}:
                return "bad step"
            cur = rhs if step == "!" else step
        return "ok" if cur == rhs else "ends elsewhere"


class DropAny(ProofChecker):
    """Lets the zero rule drop any term, not only a 0."""

    def explain(self, goal, proof):
        cur, rhs = goal.split("=")
        for step in proof.split(";"):
            t = cur.split("+")
            drops = {"+".join(t[:i] + t[i + 1:]) for i in range(len(t))} if len(t) > 1 else set()
            if step not in one_step(cur) | drops | {"!"}:
                return "bad step"
            cur = rhs if step == "!" else step
        return "ok" if cur == rhs else "ends elsewhere"


GOAL = "c+0+a+b=a+c+b"
BAD = [(GOAL, "a+c+b"), (GOAL, "c+a+b;c+a+b;a+c+b"), (GOAL, "c+b;a+c+b"), (GOAL, ""),
       ("c+0+a+b=a+c", "c+a+b;c+a;a+c"), ("c+0+a+b=a+b+c+d", "c+a+b;a+c+b;a+b+c+d")]
print("goal           proof                   true  last-only  stand-still  drop-any")
for goal, proof in [(GOAL, "c+a+b;a+c+b"), *BAD]:
    scores = [cls().check(goal, proof) for cls in (ProofChecker, LastOnly, StandStill, DropAny)]
    print(f"{goal:14} {proof!r:22} " + "  ".join(f"{s:5.0f}" for s in scores))
