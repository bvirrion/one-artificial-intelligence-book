from lab.evalstats import mean_ci
from proxies import plain, policy

N, THRESHOLD, STEP = 40, 0.80, "sqr"
for seed in range(1, 9):
    score = mean_ci(plain(policy(seed=seed), STEP, N, seed=3), method="wilson", level=0.90)
    point = "above" if score.estimate >= THRESHOLD else "below"
    print(f"seed {seed}: {STEP} {score}  point: {point}")
