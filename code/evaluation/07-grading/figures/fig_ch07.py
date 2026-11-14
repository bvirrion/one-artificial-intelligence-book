"""Write the chart data of ch. 7: the judge's score against reply length for right and wrong
replies, the pairwise judge's flips by margin, and three graders' confusion with the truth."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from describe import replies, rubric  # noqa: E402
from judges import judge, pairs  # noqa: E402
from lab.raters import majority  # noqa: E402

OUT = ROOT / "figdata/evaluation/07-grading"
OUT.mkdir(parents=True, exist_ok=True)
test = replies(1000, seed=2)
words, texts = [w for w, *_ in test], [r for _, r, _ in test]
truth = np.array([g == 3 for *_, g in test], dtype=np.int8)
p = judge("point")(words, texts)
rows = [f"{len(t)},{int(g)},{s:.4f}" for t, g, s in zip(texts, truth, p, strict=True)]
(OUT / "length.csv").write_text("length,right,score\n" + "\n".join(rows) + "\n", encoding="utf8")

test2 = pairs(1000, seed=22, first=0.5)
ask = judge("pair")
w2 = [w for w, *_ in test2]
ab = np.array(ask(w2, [a + "|" + b for _, a, b, _ in test2])) > 0.5
ba = np.array(ask(w2, [b + "|" + a for _, a, b, _ in test2])) > 0.5
margin = np.array([abs(rubric(w, a) - rubric(w, b)) for w, a, b, _ in test2])
rows = [f"{m},{(margin == m).sum()},{(ab == ba)[margin == m].mean():.4f}" for m in (1, 2, 3)]
(OUT / "flips.csv").write_text("margin,pairs,flips\n" + "\n".join(rows) + "\n", encoding="utf8")

rng = np.random.default_rng(0)  # s11's raters
labels = np.array([np.where(rng.random(1000) < a, truth, 1 - truth)
                   for a in (0.95, 0.92, 0.90, 0.88, 0.85)], dtype=np.int8)
graders = {"program": np.array([rubric(w, r) == 3 for w, r in zip(words, texts, strict=True)]),
           "judge": np.array(p) > 0.5, "raters": majority(labels[:3]).astype(bool)}
t = truth.astype(bool)
for name, g in graders.items():  # rows: truth pass, truth fail; columns: grader pass, fail
    cells = [(t & g).sum(), (t & ~g).sum(), (~t & g).sum(), (~t & ~g).sum()]
    rows = [f"{x},{y},{n}" for (y, x), n in zip(((0, 0), (0, 1), (1, 0), (1, 1)), cells,
                                                strict=True)]
    (OUT / f"confusion_{name}.csv").write_text("x,y,count\n" + "\n".join(rows) + "\n",
                                               encoding="utf8")
