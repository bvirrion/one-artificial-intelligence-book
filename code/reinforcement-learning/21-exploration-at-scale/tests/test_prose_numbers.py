"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("finds it in 2\\,216 episodes on average", "s03_count", "first reward after 2216.3 episodes on average"),
    ("1\\,053.4 at $N = 10$", "s01_sea", "first reward after 1053.4 episodes on average (2^N = 1024)"),
    ("Epsilon-greedy needs 25.2 at $N = 2$, 322.8 at $N = 3$ and at least 5\\,959.2 at $N = 4$, where 3 seeds of 100 "
     "never find it", "s01_sea", "mean 5959.2, median 1507.0; 3 of 100 seeds still without a reward at 30,000"),
    ("322.8 at $N = 3$", "s01_sea", "mean 322.8, median 61.5"),
    ("random play needs 13.9", "s01_sea", "N 4: random play, first reward after 13.9 episodes"),
    ("grows 18.5 times, against 20 for the formula", "s02_formula", "measured growth from N 3 to N 4: x18.5; the "
     "formula's x20 a row"),
    ("$2.47 \\times 10^{15}$ ages of the universe", "s02_formula", "1.07e+33 s, 2.47e+15 times the age of the universe"),
    ("$2.92 \\times 10^6$ of them", "s02_formula", "1.27e+24 s, 2.92e+06 times the age of the universe"),
    ("17.9 episodes at $N = 5$ and 2\\,216.3 at $N = 30$, at most 2\\,915", "s03_count",
     "first reward after 2216.3 episodes on average, at most 2915"),
    ("grows as $N^{2.69}$", "s03_count", "episodes grow as N^2.69"),
    ("With $\\beta = 0.001$, 11 seeds of 100", "s04_scale", "bonus beta 0.001 : 11 of 100 seeds paid"),
    ("from 9.4\\% at $\\beta = 0.01$ to 1.1\\% at 10", "s04_scale", "bonus beta 10 : 100 of 100 seeds paid by episode "
     "3,000; episodes 2,801-3,000 paid 1.1%"),
    ("Optimistic starts of 1 and 10 find it on no seed", "s04_scale", "optimism, Q starts at 10: 0 of 100 seeds paid"),
    ("after visiting 102, 76 and 107 of the 121 cells", "s05_maze", "goals in the last 10 batches 0; cells visited 76"),
    ("first at 20\\,416, 22\\,208 and 15\\,632 steps, and 277, 234 and 391 times", "s06_hash",
     "seed 2: first goal at step 15632; goals in the last 10 batches 391; cells visited 121 of 121"),
    ("RND's error is $5.15 \\times 10^{-6}$ there and $1.38 \\times 10^{-3}$", "s07_rnd",
     "left room, trained on, 5.15e-06; on the right room, never seen, 1.38e-03"),
    ("A predictor copied from its target errs by exactly 0 on both", "s07_rnd",
     "copy of the target: error on the left room, trained on, 0.00e+00; on the right room, never seen, 0.00e+00"),
    ("RND reaches the goal on one seed of three, once in the last 10 batches", "s07_rnd",
     "RND, seed 2: first goal at step 52592; goals in the last 10 batches 1"),
    ("$1.39 \\times 10^{-2}$ to $1.27 \\times 10^{-2}$, above the floor of $5.17 \\times 10^{-3}$", "s08_tv",
     "curiosity, 1,000 batches: error in front of the TV 1.27e-02, elsewhere 5.88e-03"),
    ("the count spends 64--66\\% of its steps in front of it", "s08_tv",
     "count with the TV: share of steps in front of it 63.8%, 64.5%, 65.6%; goals in the last 10 batches 0, 0, 0"),
    ("curiosity 43--46\\% and RND 14--20\\%", "s08_tv",
     "rnd with the TV: share of steps in front of it 15.1%, 20.3%, 14.4%; goals in the last 10 batches 5, 4, 1"),
]


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split()), evidence


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_first_reward_figure_numbers():
    count = {int(r["N"]): float(r["episodes"]) for r in rows("first_count.csv")}
    assert count[30] == 2216 and round(2**30 / 2216.3, -3) == 484_000 and "484\\,000 times fewer" in TEX
    eps = {int(r["N"]): float(r["episodes"]) for r in rows("first_epsilon_formula.csv")}
    assert eps[10] < 1e14 < eps[11] and "leaves the chart at $N = 11$" in TEX


def test_visit_figure_numbers():
    import numpy as np
    shares = {}
    for method in ("none", "count", "rnd", "curiosity"):
        r = rows(f"visits_{method}.csv")
        v = {(int(x["x"]), int(x["y"])): 10 ** float(x["v"]) - 1 for x in r}
        shares[method] = sum(n for (i, _), n in v.items() if i >= 5) / sum(v.values())
        if method == "count":
            assert round(v[(10, 0)]) == 319
    assert [round(100 * shares[m], 1) for m in ("none", "count", "rnd", "curiosity")] == [23.4, 53.2, 6.4, 12.0]
    assert "spends 53\\% of its steps in the right room and reaches the goal 319 times" in TEX
    assert "spend 23\\%, 6.4\\% and 12\\% there" in TEX and np.isclose(4 / 121, 0.033, atol=5e-4)


def test_tv_figure_numbers():
    r = rows("tv.csv")
    off = {m: [float(x["share"]) for x in r if x["method"] == m and x["tv"] == "0"] for m in ("rnd", "curiosity")}
    assert [round(100 * s) for s in off["rnd"]] == [7, 10, 7] and "from 7--10\\% without the TV" in TEX
    assert [round(100 * s) for s in off["curiosity"]] == [4, 5, 3] and "goes from 3--5\\%" in TEX
    count_off = [int(x["goals"]) for x in r if x["method"] == "count" and x["tv"] == "0"]
    assert count_off == [277, 234, 391] and "234 to 391 times per 10 batches" in TEX


def test_hand_numbers_in_the_text():
    universe = 13.77e9 * 365.25 * 24 * 3600
    assert math.isclose(20**30 / 1e6 / universe, 2.47e15, rel_tol=0.01)
    assert round(8 / 12 / 129, 5) == 0.00517 and "8/(12 \\times 129) = 5.17 \\times 10^{-3}" in TEX
    assert round(1.39e-2 - 7.28e-3, 4) == 0.0066 and round(1.27e-2 - 5.88e-3, 4) == 0.0068
    assert round(2.08e-4 / 6.63e-7, -2) == 300 and round(6.13e-5 / 2.99e-7, -2) == 200
    assert round(1 - 5.88 / 7.28, 2) == 0.19 and "falls by a fifth" in TEX
    assert (0.1 / 0.0005) ** 2 == 40_000 and round((0.001 / 0.0005) ** 2) == 4 and "4 visits for $\\beta = 0.001$" in TEX
    assert 10 * 20 == 200 and "credited with up to 200" in TEX
    assert 8 + 9 + 9 == 26 and "at least 26 moves away" in TEX and 16 * 128 == 2048 and 60_000 // 2048 == 29
    assert 121 - 76 == 45 and "missed up to 45" in TEX
    assert round(5.15e-6 * 268, 5) == 0.00138
