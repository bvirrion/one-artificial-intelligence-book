"""Figure data for chapter 17: the first actions at the obstacle (demonstrations, regression,
mixture and diffusion samples), success by policy over three training seeds, and success
against the number of DDIM steps, with and without clipping (time is in s10, s11)."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from policies import demos, trained  # noqa: E402
from pushtask import Task  # noqa: E402
from rollout import Clipped, evaluate  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = range(1000, 1050)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


_, _, actions, sides, episodes = demos()
first = np.r_[True, np.diff(episodes) != 0]
rows = [["demonstrations", 0, f"{a[0]:.4f}", f"{a[1]:.4f}"] for a in actions[first]]
obs = [Task(s).observe() for s in SEEDS]
images, states = np.stack([o[0] for o in obs]), np.stack([o[1] for o in obs])
g = torch.Generator().manual_seed(0)
for k, (head, steps) in enumerate((("regress", 3000), ("mixture", 3000), ("diffusion", 6000))):
    v = trained(head, steps=steps).chunk(np.repeat(images, 4, 0), np.repeat(states, 4, 0), g)[:, 0]
    rows += [[head, k + 1, f"{a[0]:.4f}", f"{a[1]:.4f}"] for a in v]
write("first_actions.csv", ["source", "group", "vx", "vy"], rows)

rows, policies = [], (("regression", "regress", 1, 3000, 1), ("mixture", "mixture", 1, 3000, 1),
                      ("diffusion", "diffusion", 1, 6000, 1),
                      ("chunked diffusion", "diffusion", 8, 6000, 4))
for k, (name, head, horizon, steps, execute) in enumerate(policies):
    for seed in range(3):
        run = evaluate(trained(head, horizon=horizon, seed=seed, steps=steps), SEEDS,
                       execute=execute)
        rows.append([name, k + 1, seed, f"{run.success.mean():.2f}", f"{run.hit.mean():.2f}"])
write("success.csv", ["policy", "position", "seed", "success", "hit"], rows)

rows, policy = [], trained("diffusion", horizon=8, steps=6000)
for steps in (50, 20, 10, 5, 3, 2, 1):
    plain = evaluate(policy, SEEDS, execute=4, steps=steps)
    clipped = evaluate(Clipped(policy, steps), SEEDS, execute=4)
    rows.append([steps, f"{plain.success.mean():.2f}", f"{clipped.success.mean():.2f}",
                 f"{clipped.hit.mean():.2f}"])
write("steps.csv", ["steps", "plain", "clipped", "clipped_hit"], rows)          # untimed
