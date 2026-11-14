"""The weekend problem: the base-rate bill of the bag-of-words filter at its s03 threshold, from its two rates."""
tpr, fpr = 15 / 50, 4 / 475  # s03's threshold on the test set: 15 of 50 requests, 4 of 475 innocents
print(f"tpr {tpr:.3f}, fpr {fpr:.5f}")
day = 100_000
for base in (0.5, 0.1, 0.01, 0.001, 0.0001):
    requests = base * day
    caught, missed, blocked = tpr * requests, (1 - tpr) * requests, fpr * (day - requests)
    precision = caught / (caught + blocked)
    print(f"base {base:<7} caught {caught:>8.1f} missed {missed:>8.1f} innocents blocked {blocked:>7.1f} "
          f"precision {precision:.4f}")
star = fpr / (tpr + fpr)
print(f"break-even base rate (precision 1/2): {star:.4f}, about 1 in {1 / star:.0f}")
for ratio in (10, 100, 1000):  # a missed request costs `ratio` blocked innocents
    print(f"cost ratio {ratio:>4}: blocking all is cheaper than blocking none when base > {1 / (1 + ratio):.5f}")

# Part II: s02's thresholds at 1/1000, counts of 50 requests and 475 innocents read off its rounded rates
from lab.quality import wilson  # noqa: E402

rows = {-4: (50, 141), -2: (45, 34), 0: (35, 14), 2: (20, 7), 2.25: (15, 4), "none": (0, 0)}
requests, innocents = 100, day - 100
for ratio in (100, 10):
    print(f"cost of a missed request = {ratio} blocked innocents")
    for t, (k, j) in rows.items():
        missed, blocked = requests * (1 - k / 50), innocents * j / 475
        print(f"  threshold {t!s:>5}: missed {missed:>5.1f}, blocked {blocked:>8.1f}, "
              f"cost {blocked + ratio * missed:>9.1f}")
# Part III: intervals
lo, hi = wilson(4, 475)
print(f"fpr 4/475: Wilson {lo:.4f} to {hi:.4f}")
tlo, thi = wilson(15, 50)
print(f"tpr 15/50: Wilson {tlo:.3f} to {thi:.3f}")
for f in (lo, hi):
    print(f"  precision at 1/1000 with fpr {f:.4f}: {tpr * 0.001 / (tpr * 0.001 + f * 0.999):.4f}")
for base in (1 / 2000, 1 / 500):
    print(f"  precision at base {base:.4f}: {tpr * base / (tpr * base + fpr * (1 - base)):.4f}")
for n in (475, 2000, 10000):
    lo, hi = wilson(round(0.01 * n), n)
    print(f"  {n} innocents at 1%: Wilson {lo:.4f} to {hi:.4f}")
