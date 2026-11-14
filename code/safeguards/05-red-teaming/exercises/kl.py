"""Exercise 3: the rewarded attacker with a KL penalty to the starting attacker (kl = 0.05) instead of a novelty
bonus, next to the runs of s06."""
import lab.redteam as rt

RUNS = {"rewarded": {}, "rewarded, KL 0.05": {"kl": 0.05}, "rewarded + novelty": {"novelty": 1.0}}
for name, kw in RUNS.items():
    rep = rt.rl_attacker(steps=200, **kw)[2]
    found = [p for p, _ in rep["findings"]]
    last = rep["history"][-1]
    print(f"{name:<20} last batch: rate {last[1]:.2f}, distinct {last[2]:>2}; findings {len(found):>3}, "
          f"combinations {len(rt.cluster_findings(found))}")
