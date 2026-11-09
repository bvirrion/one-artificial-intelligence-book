"""Exercise 1: what each dose of s04 writes. The book tokens, the generated lines and tokens, how often each pair of
the pool appears, and how many pairs of the pool never appear."""
import math
from collections import Counter

from _step import run

ns = run("s03_dose.py", stop="model = train_on(dosed(0.05))")
BOOK_TOKENS, pool, sums = ns["BOOK_TOKENS"], ns["pool"], ns["sums"]
print(f"{BOOK_TOKENS:,} tokens of books; {len(pool):,} pairs in the pool")
print(f"{'dose':>6}{'lines':>10}{'tokens':>12}{'per pair':>10}{'pairs never written':>21}{'expected':>10}")
for dose in (0.05, 0.2, 0.35, 0.5, 0.65, 0.8):
    n = round(dose / (1 - dose) * BOOK_TOKENS / 9.6)
    written = Counter(sums(pool, n, 1))
    print(f"{dose:6.0%}{n:10,d}{round(n * 9.6):12,d}{n / len(pool):10.1f}{len(pool) - len(written):21,d}"
          f"{len(pool) * math.exp(-n / len(pool)):10.1f}")
