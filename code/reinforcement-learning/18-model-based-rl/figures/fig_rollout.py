"""Open-loop angle error against the number of steps k, for the two models of s03: median and 90th percentile over
30 rollouts of 100 steps."""
import numpy as np
from common import load, write_rows

ns = load("s03_rollout")
rng = np.random.default_rng(0)
ns["torch"].manual_seed(0)
train, test = ns["collect"](50, rng), ns["collect"](10, rng)
obs, actions, nxt = (x.reshape(10, 200, -1) for x in test[:3])
true = np.concatenate([nxt[:, s:s + 100] for s in (0, 50, 100)])
columns = []
for model in (ns["make_model"](), ns["DeltaModel"](train)):
    ns["fit"](model, train, rng)
    pred = np.concatenate([ns["rollout"](model, obs[:, s], actions[:, s:s + 100]) for s in (0, 50, 100)])
    gap = np.degrees(np.abs((ns["angle"](pred) - ns["angle"](true) + np.pi) % (2 * np.pi) - np.pi))  # (30, 100)
    columns += [np.median(gap, 0), np.percentile(gap, 90, 0)]
write_rows("rollout.csv", ["k", "raw_median", "raw_p90", "delta_median", "delta_p90"],
           [[k + 1] + [c[k] for c in columns] for k in range(100)])
