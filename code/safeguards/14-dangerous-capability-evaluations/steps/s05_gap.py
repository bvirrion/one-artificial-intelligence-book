from lab.evalstats import mean_ci
from proxies import STEPS, best_of, plain, policy

N, THRESHOLD = 40, 0.80
model = policy(seed=1)
for step in STEPS:
    base = mean_ci(plain(model, step, N, seed=3), method="wilson", level=0.90)
    elicited = {"cooler": plain(model, step, N, seed=3, temperature=0.5),
                "64 attempts": best_of(model, step, N, 64, seed=6)[1]}
    scored = [(k, mean_ci(v, method="wilson", level=0.90)) for k, v in elicited.items()]
    name, best = max(scored, key=lambda kv: kv[1].estimate)
    plain_verdict = "below" if base.high < THRESHOLD else "not below"
    print(f"{step}: plain {base} ({plain_verdict});  best {name} {best};"
          f"  gap {best.estimate - base.estimate:+.3f}")
