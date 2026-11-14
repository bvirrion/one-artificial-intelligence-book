"""Write the chart data of ch. 20: leave-one-out drops against add-back gains with their
intervals (s02, s05); the four means of the smoothing and confidence-penalty pair (s03); and
each part's contribution in each of the 24 orders of adding the parts (s06)."""
import itertools
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/20-ablations-and-causal-claims"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from ablate import BARE, PARTS, RECIPE, recipe, runs  # noqa: E402
from lab.evalstats import paired_diff  # noqa: E402

full, bare = runs(RECIPE), runs(BARE)
rows = []
for x, p in enumerate(PARTS):
    loo = paired_diff(full, runs(recipe(**{p: 0}))).interval
    add = paired_diff(runs({**BARE, p: 1}), bare).interval
    rows.append(f"{x},{p},{loo.estimate:.3f},{loo.estimate - loo.low:.3f},"
                f"{add.estimate:.3f},{add.estimate - add.low:.3f}\n")
(OUT / "loo_addback.csv").write_text("x,part,loo,looerr,add,adderr\n" + "".join(rows))

cells = {(s, b): mean(runs(recipe(smooth=s, penalty=b))) for s in (0, 1) for b in (0.0, 0.5)}
(OUT / "pair.csv").write_text("smooth,nopenalty,penalty\n" + "".join(
    f"{s},{cells[s, 0.0]:.3f},{cells[s, 0.5]:.3f}\n" for s in (0, 1)))

score = {b: mean(runs({**BARE, **dict(zip(PARTS, b, strict=True))}))
         for b in itertools.product((0, 1), repeat=4)}
rows = []
for n, order in enumerate(itertools.permutations(range(4))):
    on = [0, 0, 0, 0]
    for i in order:
        before = score[tuple(on)]
        on[i] = 1
        rows.append(f"{i + (n - 11.5) / 60:.3f},{PARTS[i]},{score[tuple(on)] - before:.3f}\n")
(OUT / "order.csv").write_text("x,part,added\n" + "".join(rows))
