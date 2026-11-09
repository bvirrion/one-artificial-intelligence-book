"""Spread of the ordinary and per-decision importance-sampling estimates (batches of 100 episodes, 200 batches)
against the horizon, with the true truncated value."""
import numpy as np
from common import load, write_rows

ns = load("s09_importance")
env = ns["grid"]()
pi, beta = ns["soft_greedy"](ns["exact_q"](env)), ns["logger_probs"](env.n_states, 0.3)
log, _ = ns["collect"](env, ns["logger"](0.3), 20_000, 1)
episodes, current = [], []
for s, a, r, _, done in log:
    current.append((s, a, r))
    if done or len(current) == 50:
        episodes, current = episodes + [current], []
rows = []
for horizon in range(1, 21):
    ordinary, per_decision = (x.reshape(200, 100).mean(1) for x in ns["importance"](episodes, pi, beta, horizon))
    rows.append([horizon, ns["truncated_value"](env, pi, horizon), float(ordinary.mean()), float(ordinary.std()),
                 float(per_decision.mean()), float(per_decision.std()), float(np.abs(ordinary).max())])
    print(rows[-1])
write_rows("importance.csv", ["horizon", "true", "ordinary", "ordinary_sd", "per_decision", "per_decision_sd",
                              "ordinary_max"], rows)
