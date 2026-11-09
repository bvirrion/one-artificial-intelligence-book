"""The acceptance run: greedy return of each seed; and three numbers of the dashboard, median of ten seeds, for PPO,
for PPO with the rewards not scaled, and for the mutant that takes a time limit for a fall."""
import numpy as np
from common import OUT, step_globals, write_rows

ns = step_globals("s09_ablation")
runs = ns["acceptance_run"]()
variants = {"ppo": runs, "unscaled": ns["acceptance_run"](*ns["REMOVALS"]["reward scale"]),
            "timelimit": ns["acceptance_run"](*ns["MUTANTS"]["time limit as a fall"])}
steps = [row["steps"] for row in runs[0]["dashboard"]]
write_rows(OUT / "acceptance.csv", ["steps"] + [f"seed{run['seed']}" for run in runs],
           [[s] + [run["dashboard"][k]["greedy"] for run in runs] for k, s in enumerate(steps)])
header, columns = ["steps"], []
for name, rs in variants.items():
    for key, short in (("approx_kl", "kl"), ("explained_variance", "ev"), ("entropy", "entropy")):
        header.append(f"{name}_{short}")
        columns.append(np.median([[row[key] for row in run["dashboard"]] for run in rs], 0))
write_rows(OUT / "dashboard.csv", header, [[s] + [c[k] for c in columns] for k, s in enumerate(steps)])
