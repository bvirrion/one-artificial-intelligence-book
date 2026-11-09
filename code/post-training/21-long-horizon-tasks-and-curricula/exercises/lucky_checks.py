"""How often a stage check of 100 held-out sums reaches a threshold by luck: the chance that a
model whose true score is p scores at least the threshold on one check, and on at least one of
the 20 checks a stage of 1,000 updates gets, with checks every 50 updates."""
from math import comb


def tail(p: float, need: int, n: int = 100) -> float:
    return sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(need, n + 1))


print("true score   threshold   one check   any of 20 checks")
for threshold in (0.8, 0.95):
    for p in (0.7, 0.75, 0.8, 0.85, 0.9):
        one = tail(p, round(threshold * 100))
        print(f"{p:10.2f} {threshold:11.2f} {one:11.4f} {1 - (1 - one) ** 20:18.4f}")
