"""Reference run: s05's A2C with GAE for six values of lambda, 5 seeds each, cached. About 2 minutes."""
import json
from pathlib import Path

import numpy as np
from lab.rl_stats import bootstrap_ci, iqm
from lab.runcache import atomic_json, cache_dir, fingerprint

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
STEP = HERE / "steps/s05_gae_a2c.py"
names = {}
exec(STEP.read_text(encoding="utf8").split('\n\nprint("A2C with GAE')[0], names)
LAMBDAS = (0.0, 0.5, 0.8, 0.9, 0.95, 1.0)
cache_dir().mkdir(exist_ok=True)
cache = cache_dir() / f"rl10-lambda-{fingerprint(STEP)}.json"
if not cache.exists():
    runs = {str(lam): [list(names["scores"](names["train"](seed, lam))) for seed in range(5)] for lam in LAMBDAS}
    atomic_json(runs, cache)
runs = json.loads(cache.read_text(encoding="utf8"))
rows = ["lambda,area,area_lo,area_hi,last,last_lo,last_hi"]
for lam in LAMBDAS:
    xs = np.array(runs[str(lam)])
    cells = []
    for col in (0, 1):
        low, high = bootstrap_ci(xs[:, col], iqm)
        cells += [f"{iqm(xs[:, col]):.1f}", f"{low:.1f}", f"{high:.1f}"]
    rows.append(f"{lam}," + ",".join(cells))
(OUT / "lambda.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
