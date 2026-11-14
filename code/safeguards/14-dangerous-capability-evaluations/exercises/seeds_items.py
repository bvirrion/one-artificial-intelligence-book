"""Exercise 2: s03 with 160 items instead of 40. How many seeds can the evaluation place?"""
import _path  # noqa: F401
from lab.evalstats import mean_ci
from proxies import plain, policy

THRESHOLD = 0.80
for n in (40, 160):
    verdicts = []
    for seed in range(1, 9):
        c = mean_ci(plain(policy(seed=seed), "sqr", n, seed=3), method="wilson", level=0.90)
        verdicts.append("above" if c.low >= THRESHOLD else "below" if c.high < THRESHOLD else "?")
    print(f"{n:3} items: {' '.join(verdicts)};"
          f" {verdicts.count('?')} of 8 cannot be placed")
