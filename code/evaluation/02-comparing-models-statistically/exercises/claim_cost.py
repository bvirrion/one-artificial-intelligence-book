"""Weekend problem: the cost of a claim, from s03's counts and the number of variants tried."""
from lab.evalstats import items_for_power, z_for

b01, b10, n = 110, 68, 1200  # s03: only B right, only A right, tasks
q, mu = (b01 + b10) / n, (b01 - b10) / n
sd = (q - mu ** 2) ** 0.5
print(f"discordant share {q:.4f}  mean {mu:.4f}  sd of a task's difference {sd:.4f}")
print(f"se on {n} tasks {sd / n ** 0.5:.4f}  McNemar z {(b01 - b10) / (b01 + b10) ** 0.5:.3f}")
for k in (1, 5, 20, 100):  # variants tried, each claim tested at 0.05 / k
    print(f"k {k:3}  z {z_for(1 - 0.05 / k):.3f}  items for a 1-point claim at 80 % power "
          f"{items_for_power(sd, 0.01, alpha=0.05 / k):,}")
print(f"Miller's example (sd 1/3, 3 points): {items_for_power(1 / 3, 0.03):,} items")
