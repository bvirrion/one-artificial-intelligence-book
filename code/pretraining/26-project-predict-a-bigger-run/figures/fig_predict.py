"""Chart data: the chapter's 13 small runs, the kaplan law fitted to them and its 90 % band along the data axis for
the G4 and G5 sizes (s03, s04), the runs outside the pool that test it, among them the big run (s05, s08); and each
forecast's error against the big run (s06).

The law and its resamples are refitted here from the cached runs, which trains nothing; about a minute. Writes
through lab.runlog.write_csv.
"""
import json
from pathlib import Path

import numpy as np
from lab.runcache import cache_dir
from lab.runlog import write_csv
from lab.scaling import GRIDS, GridPoint, Prediction, bootstrap_law, fit_best, run_point, size_of, small_pool

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name

if __name__ == "__main__":
    rows = small_pool(size_of(GridPoint.tier("G4", 2**20)), 2**20)
    write_csv(OUT / "small.csv", parameters=[r["parameters"] for r in rows], tokens=[r["tokens_seen"] for r in rows],
              loss=[r["held_out"] for r in rows])
    law, samples = fit_best(rows, "kaplan"), bootstrap_law(rows, "kaplan", n=1000, seed=0)
    D = np.geomspace(2**18, 2**22 * 1.25, 40)
    band = {}
    for name in ("G4", "G5"):
        P = size_of(GridPoint.tier(name, 2**20))
        draws = np.array([s.predict(P, D) for s in samples.laws])
        band |= {f"{name}_fit": law.predict(P, D), f"{name}_low": np.percentile(draws, 5, axis=0),
                 f"{name}_high": np.percentile(draws, 95, axis=0)}
    write_csv(OUT / "law.csv", tokens=D, **band)
    cached = {(p.name, p.tokens): p for p in GRIDS["core"] + GRIDS["extra"] if p.seed == 1}
    tests = [("G4", run_point(cached["G4", 2**22])), ("G5", run_point(cached["G5", 2**20]))]  # trained in ch. 18
    big = json.loads((cache_dir() / "pretraining-26" / "big" / "result.json").read_text(encoding="utf8"))
    write_csv(OUT / "tests.csv", tokens=[r["tokens_seen"] for _, r in tests] + [2**22],
              loss=[r["held_out"] for _, r in tests] + [big["held_out"]],
              parameters=[r["parameters"] for _, r in tests] + [size_of(GridPoint.tier("G5", 2**22))])
    p = Prediction.read(cache_dir() / "pretraining-26" / "prediction.json")
    write_csv(OUT / "target.csv", tokens=[2**22], point=[p.point], low=[p.low], high=[p.high])
    errors = {f"chosen ({p.plan['form']})": p.point - big["held_out"]}
    errors |= {name: value - big["held_out"] for name, value in p.rivals.items()}
    order = sorted(errors, key=lambda k: abs(errors[k]))
    print("rivals, by rank: " + "; ".join(order))  # the chart's labels, in this order
    write_csv(OUT / "rivals.csv", rank=list(range(len(order))), error=[errors[k] for k in order],
              low=[p.low - big["held_out"]] * len(order), high=[p.high - big["held_out"]] * len(order))
