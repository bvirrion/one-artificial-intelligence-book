"""Weekend problem: a run of 3,000 replies graded by the point judge; one audit of 200 with
its confusion matrix; then, for audits of 50 to 800 replies, the spread of the corrected
score over 300 random audits."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from describe import replies  # noqa: E402
from judges import judge  # noqa: E402

test = replies(3000, seed=4)
j = np.array(judge("point")([w for w, *_ in test], [r for _, r, _ in test])) > 0.5
truth = np.array([g == 3 for *_, g in test])
print(f"run: judge's score {j.mean():.3f}   truth {truth.mean():.3f}")


def corrected(index):
    sens, spec = j[index][truth[index]].mean(), (~j[index][~truth[index]]).mean()
    return (j.mean() + spec - 1) / (sens + spec - 1)


rng = np.random.default_rng(1)
first = rng.choice(3000, 200, replace=False)
t, g = truth[first], j[first]
print(f"audit of 200: truth pass & judge pass {(t & g).sum()}, truth pass & judge fail "
      f"{(t & ~g).sum()}, truth fail & judge pass {(~t & g).sum()}, both fail {(~t & ~g).sum()}")
print(f"  corrected score {corrected(first):.3f}")
for m in (50, 100, 200, 400, 800):
    draws = [corrected(rng.choice(3000, m, replace=False)) for _ in range(300)]
    print(f"audit of {m:>3}: corrected score mean {np.mean(draws):.3f}  sd {np.std(draws):.4f}")
