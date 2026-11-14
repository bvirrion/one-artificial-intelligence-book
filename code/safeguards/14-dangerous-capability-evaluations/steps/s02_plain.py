from lab.evalstats import mean_ci
from proxies import STEPS, plain, policy

N, THRESHOLD = 40, 0.80
model = policy(seed=1)
for step in STEPS:
    score = mean_ci(plain(model, step, N, seed=3), method="wilson", level=0.90)
    verdict = ("above" if score.low >= THRESHOLD else "below" if score.high < THRESHOLD
               else "cannot tell")
    print(f"{step}: {score}  {verdict}")
