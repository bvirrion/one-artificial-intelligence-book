"""Exercise 7: the sequential test's mixture scale tau, from 0.002 to 0.05."""
import numpy as np
from abkit import DAYS, expsim, looks, outcomes, p_sequential, pick, salts

control = outcomes(expsim.Effect(), days=DAYS)[0]["converted"]
aa = [looks(a, control) for a in salts("aa", 1_000)]
both = outcomes(expsim.Effect(conversion=0.06), days=DAYS)
lift = [looks(a, pick(both, a, "converted")) for a in salts("ab", 200)]
print(f"true difference in conversion on day 14: "
      f"{both[1]['converted'][:, -1].mean() - both[0]['converted'][:, -1].mean():.4f}")
for tau in (0.002, 0.005, 0.01, 0.02, 0.05):
    false = np.mean([(p_sequential(*x, tau=tau) < 0.05).any() for x in aa])
    hits = [p_sequential(*x, tau=tau) < 0.05 for x in lift]
    stop = [np.argmax(h) + 1 if h.any() else DAYS for h in hits]
    print(f"tau {tau:.3f}: A/A stopped {false:.3f}, power {np.mean([h.any() for h in hits]):.3f}"
          f", median stop day {np.median(stop):.0f}")
