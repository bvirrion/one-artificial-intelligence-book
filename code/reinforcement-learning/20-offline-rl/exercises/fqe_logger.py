"""Exercise 6: evaluate the logger itself (eps 0.3) from its own log, three ways, against the truth."""
import numpy as np
from _load import load

ns = load("s10_choose.py")
env = ns["grid"]()
beta = ns["logger_probs"](env.n_states, 0.3)
true, endless = ns["truncated_value"](env, beta, 50), ns["truncated_value"](env, beta, 2000)
print(f"the logger's true value: {true:.3f} within the grid's 50 steps, {endless:.3f} with no limit")
for episodes in (20, 200, 2000):
    log, _ = ns["collect"](env, ns["logger"](0.3), episodes, 1)
    runs = ns["episodes_of"](log)
    mc = np.mean([sum(ns["GAMMA"] ** t * r for t, (_, _, r) in enumerate(e)) for e in runs])
    fqe = ns["fqe"](log, env.n_states, beta)[env.start]
    print(f"{episodes:4d} episodes: true {true:.3f}; mean discounted return {mc:.3f}; FQE {fqe:.3f}; "
          f"per-decision IS {ns['importance'](runs, beta, beta, 50)[1].mean():.3f}")
