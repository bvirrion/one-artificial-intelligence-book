"""Imagined against real 15-step returns along the episodes of s09, for one model and for the worst member."""
import numpy as np
from common import load, write_rows

ns = load("s09_exploit")
rng = np.random.default_rng(0)
ns["torch"].manual_seed(0)
train = ns["collect"](1, rng, act=lambda o: rng.uniform(-0.3, 0.3, 1))
models = ns["ensemble"](train, rng)
planners = {"one": lambda o, s: ns["score"](ns["model_step"](models[0]), o, s),
            "worst": ns["members_step"](models, "min")}
rows = []
for name, scorer in planners.items():
    for seed in ns["STARTS"]:
        imagined, real, _ = ns["watched_episode"](scorer, seed, rng)
        rows += [[name, seed, float(i), float(r)] for i, r in zip(imagined[::5], real[::5], strict=True)]
for name in planners:
    pts = [r[1:] for r in rows if r[0] == name]
    write_rows(f"imagined_{name}.csv", ["start", "imagined", "real"], pts)
    gap = np.array([p[1] - p[2] for p in pts])
    print(name, len(pts), f"over by more than 20 on {(gap > 20).mean():.0%}; largest over {gap.max():.1f}")
