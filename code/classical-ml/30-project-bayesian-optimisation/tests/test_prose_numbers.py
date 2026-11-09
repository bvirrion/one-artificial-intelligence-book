"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output,
or recomputed here when no step prints it."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/classical-ml/{HERE.name}.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata" / "classical-ml" / HERE.name
sys.path.insert(0, str(HERE / "steps"))

CLAIMS = [
    ("reaches a mean best AUC of 0.9113 over ten seeds", "s02_random", "  mean      0.8358  0.9004  0.9065  0.9109  0.9113"),
    ("reaches 0.9161, and is ahead on nine seeds of ten", "s06_compare",
     "40 tries: random 0.9113, Bayesian 0.9161; difference +0.0048, sd 0.0034; ahead 9, level 0, behind 1"),
    ("it shrinks to 0.0018", "s11_final", "test +0.0018"),
    ("The library's defaults score 0.8973; the centre of the cube, 0.8972", "s01_objective", "CV AUC 0.8973"),
    ("The library's defaults score 0.8973; the centre of the cube, 0.8972", "s01_objective", "CV AUC 0.8972"),
    ("with a standard deviation of 0.0037 over seeds", "s02_random", "  sd        0.1162  0.0075  0.0075  0.0038  0.0037"),
    ("0.9004 after five tries, 0.9065 after ten, and only 0.0048 more", "s02_random", "0.9004  0.9065  0.9109  0.9113"),
    ("7.8 percent of the 400 random tries scored 0.5", "s07_linear", "7.8%"),
    ("the errors are a quarter of the spread and 94 percent", "s03_surrogate",
     "error sd 0.0739 against spread 0.2728, 94% within two sd"),
    ("the errors are three quarters of the spread, and 9 of the 10", "s03_surrogate",
     "error sd 0.1077 against spread 0.1462; 9 of 10 within two sd"),
    ("predicted at 0.7337 and 0.7575", "s03_surrogate", " 31   0.7337   0.1238   0.5000"),
    ("predicted at 0.7337 and 0.7575", "s03_surrogate", " 35   0.7575   0.1100   0.5000"),
    ("the evidence chose the largest noise in the grid, 0.1", "s03_surrogate", "length-scale 0.3, noise 0.1"),
    ("so $\\varphi(0)\\,s = 0.0040$", "s04_ei", "0.91   0.010    0.003989"),
    ("a standard deviation of 0.05 is worth 18 times more than one of 0.01", "s04_ei", "0.90   0.050    0.015345"),
    ("The best, 0.9182 at try 33, is a stump: depth 1, learning rate 0.37", "s05_loop",
     " 33          0.3690           1              0.284        0.431   0.9182   0.9182"),
    ("the ninth already beats them", "s05_loop", "  9          0.0824           3              3.569        0.051   0.9087"),
    ("The lead is 0.0040 at 25 tries, with a standard deviation over seeds of 0.0042, and 0.0048 at 40, with 0.0034",
     "s06_compare", "25 tries: random 0.9109, Bayesian 0.9149; difference +0.0040, sd 0.0042"),
    ("seed 6, it loses by 0.0006", "s06_compare", "  seed 6    0.9026  0.9026  0.9053  0.9159  0.9159"),
    ("With linear scales 55.5 percent of the tries score exactly 0.5, against 7.8 percent with log scales, and the mean"
     " best after 40 tries falls from 0.9113 to 0.9023", "s07_linear", "0.6517  0.8808  0.8909  0.8999  0.9023"),
    ("Of the 400 draws none falls below 1.74, though the loop's best setting for seed 0 has 0.28", "s07_linear",
     "smallest 1.74"),
    ("Ten tries after 40 random ones raise the mean best from 0.9113 to 0.9130; the loop from its own eight starts"
     " reaches 0.9161 in 40", "s09_noise_floor", "mean             0.9113                0.9130                     0.9161"),
    ("the loop ends at 0.9142, below expected improvement's 0.9161, and its tries lie a median 0.046 from an earlier"
     " try, against 0.352", "s10_mean_only", "mean only        0.8358  0.9004  0.9070  0.9133  0.9142   0.046"),
    ("Unselected tries score 0.0011 lower on their own folds than on a fresh cut", "s11_final", "mean -0.0011"),
    ("The loop's lead is 0.0048 on the folds it searched, 0.0028 on fresh cuts and 0.0018 on the test rows, where it is"
     " ahead on 8 seeds of 10", "s11_final",
     "CV best +0.0048, fresh cuts +0.0028, test +0.0018; ahead on test in 8 seeds of 10"),
    ("0.9172 and 0.9190 against 0.9055", "s11_final", "library defaults: test 0.9055"),
    ("0.9172 and 0.9190 against 0.9055", "s11_final", "mean   0.9113   0.9123   0.9172   0.9161   0.9151   0.9190"),
    ("The loop reaches 0.9159 at 40 tries, against 0.9161 in four dimensions", "s12_irrelevant",
     "Bayesian                 0.8358  0.9004  0.9076  0.9133  0.9159"),
    ("the evidence chose the longest length-scale, 0.8", "s12_irrelevant", "last length-scale 0.8"),
    ("a try costs 0.071 s; a proposal 0.008 s after 40 tries and 0.268 s after 400", "s13_seconds",
     "one try of the XGBoost objective: 0.071 s"),
    ("a try costs 0.071 s; a proposal 0.008 s after 40 tries and 0.268 s after 400", "s13_seconds",
     "one proposal with  40 tries behind it: 0.008 s"),
    ("a try costs 0.071 s; a proposal 0.008 s after 40 tries and 0.268 s after 400", "s13_seconds",
     "one proposal with 400 tries behind it: 0.268 s"),
    ("$-14.8$ against $-33.4$ for random search's first 102 tries, but per second random search's 137\\,848 tries win"
     " with $-2.75$", "s13_seconds", "Rastrigin                  137848   -2.75e+00               102   -1.48e+01   -3.34e+01"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_stumps_counted():
    rows = [line.split() for line in (OUT / "s05_loop.txt").read_text(encoding="utf8").splitlines()[11:43]]
    assert len(rows) == 32 and sum(r[2] == "1" for r in rows) == 13
    assert "13 of its 32 choices have depth 1" in TEX


def test_cliff_arithmetic():
    from s01_objective import FOLDS, SEARCH, Y
    a = FOLDS[0][0]
    p = Y[SEARCH][a].mean()
    assert (len(a), round(p, 3), round(len(a) * p * (1 - p)), round(len(a) * p * (1 - p) / 2)) == (1333, 0.363, 308, 154)
    assert "$1\\,333 \\times 0.363 \\times 0.637 \\approx 308$" in TEX and "more than 154" in TEX
    assert round((2.5 - np.log10(154.2)) / 3.5, 3) == 0.089 and "The top ninth" in TEX


def test_random_seed_facts():
    from s01_objective import settings
    from s02_random import random_search
    U, v = random_search(0)
    best = settings(U[v.argmax()])
    assert (round(v.max(), 4), best["max_depth"], round(best["min_child_weight"], 1)) == (0.9155, 1, 1.5)
    assert "Random search's own best for seed 0, 0.9155, is a stump too, with \\texttt{min\\_child\\_weight} 1.5" in TEX
    U, v = random_search(6)
    assert v.argmax() + 1 == 15 and "random search's 15th draw" in TEX


@pytest.mark.reference
def test_mean_only_crashes_without_the_floor():
    from s01_objective import objective
    from s03_surrogate import Surrogate
    from s05_loop import propose
    rng = np.random.default_rng(5)
    U = rng.random((8, 4))
    v = np.array([objective(u) for u in U])
    with pytest.raises(np.linalg.LinAlgError):
        while len(v) < 40:
            u = propose(Surrogate(U, v), U, v, rng, lambda m, s, b: m)
            U, v = np.vstack([U, u]), np.append(v, objective(u))
    gaps = [np.min(np.linalg.norm(np.delete(U, i, 0) - U[i], axis=1)) for i in range(len(U))]
    assert round(min(gaps), 4) == 0.0007 and "two points 0.0007 apart" in TEX


def rows(name):
    lines = (FIG / name).read_text(encoding="utf8").split()
    return [[float(x) for x in line.split(",")] for line in lines[1:]]


def test_figure_captions():
    b = {int(r[0]): r for r in rows("best.csv")}
    assert (round(b[40][4], 4), round(b[40][2], 4)) == (0.0024, 0.0037)
    assert all(b[k][3] > b[k][1] for k in range(20, 41)) and b[10][3] - b[10][1] < 0.0005
    s8, s32, truth = rows("slice_8.csv"), rows("slice_32.csv"), rows("slice_truth.csv")
    assert min(r[2] for r in s8) < 0.7 and max(r[3] for r in s8) > 1.0
    assert abs(max(s32, key=lambda r: r[1])[0] - max(truth, key=lambda r: r[1])[0]) < 0.1
    m = {int(r[0]): r for r in rows("measured_seconds.csv")}
    assert (round(m[40][1], 3), round(m[400][1], 2), round(m[40][2], 3)) == (0.006, 0.24, 0.064)
    assert "The proposal costs 0.006 s after 40 tries and grows to 0.24 s after 400; it equals a try, 0.064 s" in TEX
