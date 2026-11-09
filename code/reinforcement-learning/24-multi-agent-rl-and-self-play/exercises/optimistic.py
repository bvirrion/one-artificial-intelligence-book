"""Exercise 8: optimistic gradient play, each step using twice this gradient minus the last one."""
from _load import load

STEP = ("        x, y = x + lr * p * (u - p @ u), y + lr * q * (w - q @ w)"
        "  # the softmax policy gradient of p @ A @ q\n",
        "        gx, gy = p * (u - p @ u), q * (w - q @ w)  # the softmax policy gradient of p @ A @ q\n"
        "        x, y = x + lr * (2 * gx - last[0]), y + lr * (2 * gy - last[1])\n"
        "        last = gx, gy\n")
ns = load("s03_average.py", [STEP, ("    ps, qs = [], []\n", "    ps, qs, last = [], [], (0.0, 0.0)\n")])
plain = load("s03_average.py")
for name, m in (("plain", plain), ("optimistic", ns)):
    ps, qs = m["play"](m["RPS"], 100_001)
    print(f"{name:10s}: last-iterate exploitability " + ", ".join(
        f"{m['exploitability'](m['RPS'], ps[t], qs[t]):.4f} at {t:,}" for t in (1_000, 10_000, 100_000)))
