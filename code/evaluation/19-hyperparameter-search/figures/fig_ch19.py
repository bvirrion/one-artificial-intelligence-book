"""Write the chart data of ch. 19: expected best validation accuracy against the number of
settings, method and baseline (s03); best found against epochs for random search, halving at
four rates and Hyperband (s04-s07, exercise 5); and mean curves by warm-up length (s07)."""
import contextlib
import importlib
import io
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/19-hyperparameter-search"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from search import RUNGS, draws, expected_max, final, halving, pool, run  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):  # s06 prints its table on import
    hyperband = importlib.import_module("s06_hyperband").hyperband
method = [final(c) for c in pool(method=True)]
base = [final(c) for c in pool(method=False)]
(OUT / "curve.csv").write_text("n,method,baseline\n" + "".join(
    f"{n},{100 * expected_max(method, n):.3f},{100 * expected_max(base, n):.3f}\n"
    for n in range(1, 201)))

(OUT / "random.csv").write_text("epochs,best\n" + "".join(
    f"{27 * n},{100 * expected_max(base, n):.3f}\n" for n in range(1, 201)))
rows = []
for eta in (2, 3, 4, 9):
    out = [halving(s, eta) for s in draws()]
    rows.append(f"{out[0][1]},{100 * mean(final(c) for c, _ in out):.3f},halving eta {eta}\n")
out = [halving(s, rung=1) for s in draws()]
rows.append(f"{out[0][1]},{100 * mean(final(c) for c, _ in out):.3f},halving from epoch 3\n")
picks = [max(final(b[3]) for b in hyperband(d)[0]) for d in draws()]
rows.append(f"{hyperband(draws()[0])[1]},{100 * mean(picks):.3f},Hyperband\n")
(OUT / "halving.csv").write_text("epochs,best,label\n" + "".join(rows))

settings = pool(method=False)
groups = {w: [c for c in settings if c["warmup"] == w] for w in (0, 30, 100, 300)}
(OUT / "warmup.csv").write_text("epoch,w0,w30,w100,w300\n" + "".join(
    f"{e}," + ",".join(f"{100 * mean(run(c)['curve'][e] for c in g):.3f}"
                       for g in groups.values()) + "\n" for e in RUNGS))
