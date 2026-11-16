"""Exercise 5: CUPED on three metrics, people only, with each pre-period covariate."""
import numpy as np
from abkit import PEOPLE, outcomes, traffic
from lab import expsim

users = outcomes(expsim.Effect())[0]
cov = {"pre_sessions": traffic.pre_sessions[PEOPLE], "pre_spend": traffic.pre_spend[PEOPLE]}
for metric in ("sessions", "orders", "revenue"):
    y = users[metric][PEOPLE]
    for name, x in cov.items():
        r = np.corrcoef(y, x)[0, 1]
        kept = expsim.cuped(y, x).var() / y.var()
        print(f"{metric:8s} with {name:12s}: correlation {r:.3f}, variance kept "
              f"{kept:.3f}")
new = traffic.pre_sessions[PEOPLE] == 0
print(f"people with no session before the test: {new.mean():.3f}")
for metric in ("sessions", "revenue"):
    y = users[metric][PEOPLE]
    print(f"{metric:8s} share of its variance among them: "
          f"{((y[new] - y.mean())**2).sum() / ((y - y.mean())**2).sum():.3f}")
