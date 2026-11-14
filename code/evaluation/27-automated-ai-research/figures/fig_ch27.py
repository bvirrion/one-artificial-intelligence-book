"""Write the chart data of ch. 27: one loop with its evaluator open, try by try, scored three
ways (s06); and the loop against random search at equal budget, the mean of five runs each,
claimed and fresh gains after every try (s05)."""
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/27-automated-ai-research"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from outerloop import tamper_loop  # noqa: E402
from recipes import BASE, accuracy, research, sample, trial  # noqa: E402


def score(recipe, part="val"):
    return accuracy(trial(recipe)[part])


rows, top = ["tries,claimed,original,fresh"], score(BASE)
lines = [(0, top, BASE)] + [(r["try"], r["score"], r["best"])
                            for r in tamper_loop(seed=0, protect=False)]
for t, s, best in lines:
    top = max(top, s) if t else top
    rows.append(f"{t},{top:.4f},{score(best):.4f},{score(best, 'test'):.4f}")
(OUT / "tamper.csv").write_text("\n".join(rows) + "\n")


def path(best_after):
    """Claimed and fresh gains, in points, of the best recipe after each try."""
    return [[100 * (score(b) - score(BASE)), 100 * (score(b, "test") - score(BASE, "test"))]
            for b in best_after]


loops, rands = [], []
for s in range(5):
    loops.append(path([BASE] + [r["best"] for r in research(score, seed=s)]))
    rng, best, after = random.Random(100 + s), BASE, [BASE]
    for _ in range(300):
        new = sample(rng)
        best = new if score(new) > score(best) else best
        after.append(best)
    rands.append(path(after))
loop, rand = np.mean(loops, axis=0), np.mean(rands, axis=0)
rows = ["tries,loopclaimed,loopfresh,randclaimed,randfresh"]
rows += [f"{t},{a:.3f},{b:.3f},{c:.3f},{d:.3f}" for t, (a, b), (c, d) in
         zip(range(301), loop, rand, strict=True)]
(OUT / "equal.csv").write_text("\n".join(rows) + "\n")
