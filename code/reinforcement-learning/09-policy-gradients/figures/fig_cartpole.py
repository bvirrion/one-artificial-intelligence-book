"""Reference run: s09's three estimators on CartPole, 5 seeds each, cached. About 2 minutes the first time."""
import json
from pathlib import Path

import numpy as np
from lab.rl_stats import curve_band
from lab.runcache import atomic_json, cache_dir, fingerprint

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
STEP = HERE / "steps/s09_baseline.py"
names = {}
exec(STEP.read_text(encoding="utf8").split('\n\nprint("mean moves')[0], names)
VARIANTS = {"whole": (names["weights"], False), "togo": (names["to_go"], False), "baseline": (names["to_go"], True)}
cache_dir().mkdir(exist_ok=True)
cache = cache_dir() / f"rl09-cartpole-{fingerprint(STEP)}.json"
if not cache.exists():
    runs = {key: [names["train"](seed, weigh, baseline=b)[:, [0, 2]].tolist() for seed in range(5)]
            for key, (weigh, b) in VARIANTS.items()}
    atomic_json(runs, cache)
runs = json.loads(cache.read_text(encoding="utf8"))
grid = np.arange(5000, 100001, 5000)
rows = ["moves," + ",".join(f"{k}_med,{k}_lo,{k}_hi" for k in VARIANTS)]
bands = {}
for key in VARIANTS:
    curves = [np.interp(grid, *np.array(run).T) for run in runs[key]]
    bands[key] = curve_band(curves)
for i, x in enumerate(grid):
    rows.append(f"{x}," + ",".join(f"{m[i]:.1f},{lo[i]:.1f},{hi[i]:.1f}" for m, lo, hi in bands.values()))
(OUT / "cartpole.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
