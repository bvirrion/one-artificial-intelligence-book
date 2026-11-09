"""Taking PPO apart on CartPole: for each removal, the mean greedy return during training, IQM over ten seeds."""
import numpy as np
from common import OUT, interval, step_globals, write_rows

ns = step_globals("s09_ablation")
rows = []
for k, (name, change) in enumerate({"nothing": ("", "", ""), **ns["REMOVALS"]}.items()):
    runs = ns["acceptance_run"](*change)
    during = [np.mean([row["greedy"] for row in run["dashboard"]]) for run in runs]
    reach = sum(run["greedy"] >= ns["BAR"] for run in runs)
    rows.append([k, name, *interval(during), reach, int(ns["accept"](runs))])
write_rows(OUT / "ablation.csv", ["y", "removed", "iqm", "low", "high", "reach", "passes"], rows)
