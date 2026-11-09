"""The loop of s07 for three seeds, ten iterations, with the planner's return on the ten fixed starts of chapter 12
(seeds 1000 to 1009) after every second iteration; and chapter 12's SAC on the same starts, from its output."""
import re

import numpy as np
from common import HERE, load, write_rows

ns = load("s07_loop")
rows = []
for seed in range(3):
    rng = np.random.default_rng(seed)
    ns["torch"].manual_seed(seed)
    data = ns["collect"](1, rng)
    for it in range(1, 11):
        step = ns["model_step"](ns["fit"](ns["DeltaModel"](data), data, rng, steps=1500))
        played = ns["collect"](1, rng, act=lambda o, s=step, r=rng: ns["cem"](s, o, r, iterations=3)[0][0])
        data = ns["merge"](data, played)
        if it % 2 == 0:
            evaluate = np.random.default_rng(100 + seed)
            score = np.mean([ns["episode"](lambda o, s=step, r=evaluate: ns["cem"](s, o, r)[0], start)
                             for start in range(1000, 1010)])
            rows.append([seed, len(data[0]), float(score)])
            print(rows[-1], flush=True)
write_rows("loop_mb.csv", ["seed", "steps", "return"], rows)
sac = (HERE.parents[0] / "12-continuous-control" / "outputs" / "s08_sac.txt").read_text()
found = re.findall(r"after\s+([\d,]+) steps:\s+(-?[\d.]+)", sac)
write_rows("loop_sac.csv", ["steps", "return"], [[int(n.replace(",", "")), float(r)] for n, r in found])
