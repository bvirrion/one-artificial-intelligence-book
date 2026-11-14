import numpy as np
from ideas import YEAR, Idea

idea, at, check = Idea(), 1 / 3, (0.8, 0.8)  # a milestone a third of the way in
rng, n = np.random.default_rng(0), 400_000
good, days = rng.random(n) < idea.prior, rng.uniform(*idea.days, n)
bad_signal = rng.random(n) >= np.where(good, check[0], 1 - check[1])
policies = {"keep going (time already spent)": days,
            "kill at the milestone on a bad signal": np.where(bad_signal, at * days, days)}
for name, spent in policies.items():
    kept = good & ~bad_signal if "kill" in name else good
    print(f"{name:<40}{YEAR * kept.sum() / spent.sum():5.2f} results a year")
share = ((1 - at) * days * bad_signal).sum() / days.sum()
print(f"keeping going spends {share:.0%} of the year, {share * YEAR:.0f} days, "
      "past a bad signal")
lost = (good & bad_signal).sum() / good.sum()
print(f"the kill loses the {lost:.0%} of good ideas that give one")
