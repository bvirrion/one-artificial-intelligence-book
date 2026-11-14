from grading import interval, resample, share
from scipy import stats
from sizes import SEEDS, columns, curve, scores

LINE, MARGIN = 0.25, 0.15  # a straight line's jump share, and the margin fixed in s01
cols = columns("edit")
delta = [x - LINE for x in resample(lambda c: share(curve(c)), cols, n=2000)]
low, high = interval(delta)
print(f"R2: edit distance's jump share less a line's {share(curve(cols)) - LINE:+.2f}, "
      f"90% interval [{low:+.2f}, {high:+.2f}], margin +-{MARGIN}")
p_low = sum(x <= -MARGIN for x in delta) / len(delta)  # H01: the difference is <= -margin
p_high = sum(x >= MARGIN for x in delta) / len(delta)  # H02: the difference is >= +margin
print(f"    test 1, below -{MARGIN}: p = {p_low:.3f}; test 2, above +{MARGIN}: "
      f"p = {p_high:.3f}")
print(f"    equivalent only if both p < 0.05: {p_low < 0.05 and p_high < 0.05}")
jump = interval(resample(lambda c: share(curve(c)), columns("exact"), n=2000))
print(f"R1: exact match's jump share, 90% interval [{jump[0]:.2f}, {jump[1]:.2f}], bar 0.5")
for n in (400, 10_000):
    right = [int(sum(scores("exact", 16, s, n=n))) for s in SEEDS]
    low = [stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0 for k in right]  # Clopper-
    high = [stats.beta.ppf(0.975, k + 1, n - k) for k in right]  # Pearson, 95%
    print(f"R3: width 16 on {n:,} sums: right " + ", ".join(
        f"{k} [{100 * a:.2f}%, {100 * b:.2f}%]" for k, a, b in zip(right, low, high,
                                                                     strict=True)))
