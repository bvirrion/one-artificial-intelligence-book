"""Exercise 5: cloning and CQL (alpha 5) on the first 1,000 transitions of the expert log, two episodes."""
from _load import load

ns = load("s08_reveal.py")
log, _, _ = ns["make_log"](*ns["LOGS"]["expert"])
small = [x[:1000] for x in log]
for k in range(2):
    clone = ns["true_returns"](ns["clone"](small, k))[:, 0].mean()
    cql = ns["true_returns"](ns["offline_dqn"](small, k, alpha=5.0)[0])[:, 0].mean()
    print(f"seed {k}: 1,000 transitions, cloning {clone:.1f}, CQL 5 {cql:.1f}")
