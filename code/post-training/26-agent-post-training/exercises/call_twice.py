"""Exercise 4: checking a faulty tool by calling it again. The calculator of s07 is wrong on 5 % of its calls, and
which calls is fixed by the call itself. Three policies on 10,000 sums: one call; the same call twice; the call and
its mirror, b + a. A wrong result gets through when the policy answers with it.

    python exercises/call_twice.py
"""
import random

from lab.tool_env import Calculator

calc = Calculator(wrong=0.05, seed=1)
rng = random.Random(6)
sums = [(rng.randrange(100, 1000), rng.randrange(100, 1000)) for _ in range(10_000)]


def one(a, b):
    return calc((str(a), "+", str(b))), 1


def twice(a, b):
    r1, r2 = calc((str(a), "+", str(b))), calc((str(a), "+", str(b)))
    return (r1 if r1 == r2 else calc((str(b), "+", str(a)))), 2 + (r1 != r2)


def mirror(a, b):
    r1, r2 = calc((str(a), "+", str(b))), calc((str(b), "+", str(a)))
    if r1 == r2:
        return r1, 2
    r3 = calc((str(a), "-", str(-b)))  # a third way to ask, to break the tie
    return (r3 if r3 in (r1, r2) else r1), 3


for name, policy in (("one call", one), ("the same call twice", twice), ("the call and its mirror", mirror)):
    out = [policy(a, b) for a, b in sums]
    wrong = sum(r != str(a + b) for (r, _), (a, b) in zip(out, sums, strict=True))
    print(f"{name:<24} wrong answers {wrong:>4} of 10,000, calls per sum {sum(c for _, c in out) / len(out):.3f}")
