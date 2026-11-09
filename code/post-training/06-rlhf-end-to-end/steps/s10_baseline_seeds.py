from statistics import median

from lab.sft import cached

# Each run is lab.pocket.pocket_rlhf, about a minute, run once and cached; 200 policy steps of
# the 600 with a baseline.
print("seed  baseline   held-out gold at step 0   50  100  200   mean |weight|  grad norm")
best = {True: [], False: []}
for seed in (1, 2, 3):
    for baseline in (True, False):
        curve = cached("lab.pocket:pocket_rlhf", seed=seed,
                       **({} if baseline else {"steps": 200, "baseline": False}))
        curve = {row["step"]: row for row in curve["curve"] if row["step"] <= 200}
        logged = [row for step, row in curve.items() if step > 0]
        best[baseline].append(max(row["held_gold"] for row in curve.values()))
        weight, norm = sum(r["weight"] for r in logged) / len(logged), median(r["grad_norm"]
                                                                              for r in logged)
        print(f"{seed:4d}  {baseline!s:8}  "
              + "".join(f"{curve[s]['held_gold']:5.2f}" for s in (0, 50, 100, 200))
              + f"   {weight:13.2f}  {norm:9.1f}")
for baseline in (True, False):
    low, mid, high = sorted(best[baseline])
    print(f"best held-out gold in 200 steps, baseline {baseline!s:5}: "
          f"lowest {low:.2f}, median {mid:.2f}, highest {high:.2f}")
