"""Exercise 4: gradient play with a step size that falls as 1 / sqrt(t), against the constant step of s03."""
from _load import load

STEP = ("x, y = x + lr * p * (u - p @ u), y + lr * q * (w - q @ w)",
        "x, y = x + lr / np.sqrt(t + 1) * p * (u - p @ u), y + lr / np.sqrt(t + 1) * q * (w - q @ w)")
LOOP = ("    for _ in range(steps):\n        p, q = softmax(x), softmax(y)",
        "    for t in range(steps):\n        p, q = softmax(x), softmax(y)")
ns = load("s03_average.py", [STEP, LOOP])
const = load("s03_average.py")
for name, m, lr in (("constant 0.1", const, 0.1), ("0.5 / sqrt(t + 1)", ns, 0.5)):
    ps, qs = m["play"](m["RPS"], 100_001, lr=lr)
    ap, aq = m["running_mean"](ps), m["running_mean"](qs)
    print(f"{name:18s}: " + ", ".join(f"step {t:,}: last {m['exploitability'](m['RPS'], ps[t], qs[t]):.3f}, "
                                      f"average {m['exploitability'](m['RPS'], ap[t], aq[t]):.4f}"
                                      for t in (1_000, 10_000, 100_000)))
