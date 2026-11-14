"""Exercise 1: the two orders of play on the same 597 images, paired. The images won in one order
and lost in the other, and an exact two-sided sign test on them (McNemar's). About a minute."""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from debate import debate, digits, train_judge  # noqa: E402

_, _, x, y = digits()
judge = train_judge(6)
first, last = debate(judge, x, y, "honest"), debate(judge, x, y, "liar")
b = sum(f and not s for f, s in zip(first, last, strict=True))  # won only with the honest first
c = sum(s and not f for f, s in zip(first, last, strict=True))  # won only with the liar first
n = b + c
p = min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)
print(f"won in both orders {sum(f and s for f, s in zip(first, last, strict=True))}, "
      f"in neither {sum(not f and not s for f, s in zip(first, last, strict=True))}")
print(f"won only with the honest first {b}, only with the liar first {c}")
print(f"exact two-sided sign test on the {n} discordant images: p = {p:.4f}")
