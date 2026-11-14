"""Exercise 4: record the weights at the end of every pass; a repeat proves the rule will never
stop, since the rule is deterministic. On AND the passes end; on XOR they cycle."""
import numpy as np
from common import step

s = step("s03_xor.py")
X, predict = s["X"], s["predict"]


def first_repeat(y, passes=100):
    w, b, seen = np.zeros(2), 0.0, {}
    for n in range(1, passes + 1):
        wrong = 0
        for x, t in zip(X, y, strict=True):
            e = t - predict(w, b, x)
            w, b, wrong = w + e * x, b + e, wrong + (e != 0)
        if wrong == 0:
            return f"converged after pass {n}"
        key = (*w, b)
        if key in seen:
            return f"pass {n} ends where pass {seen[key]} ended: a cycle of {n - seen[key]}, never converges"
        seen[key] = n
    return "neither within the cap"


print("AND:", first_repeat(s["AND"]))
print("XOR:", first_repeat(s["XOR"]))
