import random

from lab.evalstats import mean_ci
from trainrun import curve, evaluate, run

LEVEL, N = 0.80, 200
record = run(seed=1)
truth = dict(curve(record))
rng = random.Random(6)
for update, draws in ((650, 4), (675, 10)):
    print(f"checkpoint {update}, true score {truth[update]:.3f}")
    for _ in range(draws):
        interval = mean_ci(evaluate(record, update, N, rng), method="wilson", level=0.90)
        point = "reached" if interval.estimate >= LEVEL else "below"
        ruled_out = "below" if interval.high < LEVEL else "not ruled out"
        print(f"  {interval}  point: {point:7}  interval: {ruled_out}")
