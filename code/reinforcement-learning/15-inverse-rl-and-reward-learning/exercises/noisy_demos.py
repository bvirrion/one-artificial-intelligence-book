"""Exercise 3: demonstrations sampled from a soft expert, exp(beta x true return): what maximum entropy recovers."""
import numpy as np
from _load import load

ns = load("s05_transfer.py")
SIZE, NEXT, H = ns["SIZE"], ns["NEXT"], ns["HORIZON"]
phi = ns["features"](ns["make_map"](0))
rng = np.random.default_rng(0)
starts = rng.choice(SIZE * SIZE - 1, 200)
for beta in (1.0, 3.0, 10.0):
    policy, demos = ns["soft_policy"](phi @ (beta * ns["TRUE_W"])), []
    for s in starts:
        path = [s]
        for t in range(H - 1):
            if s == SIZE * SIZE - 1:
                break
            s = NEXT[s, rng.choice(4, p=policy[t, s])]
            path.append(s)
        demos.append(path)
    *_, (_, w, gap) = ns["maxent_irl"](demos, phi, starts, lr=0.02)
    reached = np.mean([p[-1] == SIZE * SIZE - 1 for p in demos])
    print(f"beta {beta:4.1f}: demos reach the goal {reached:.0%}; recovered w {np.round(w, 2)}, "
          f"w / beta {np.round(w / beta, 3)}; gap {np.round(gap, 3)}")
