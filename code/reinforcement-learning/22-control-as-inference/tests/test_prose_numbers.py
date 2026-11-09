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
    ("The 16 shortest paths each weigh $e^{-4} = 0.0183$, but together hold 2.8\\%", "s01_paths",
     "return -4: 16 paths, weight exp(-4) = 0.0183 each, 2.8% of all"),
    ("the 4\\,060 paths that never reach the goal hold 95.9\\%", "s01_paths", "return -6: 4060 paths"),
    ("Right, toward the goal, gets 0.271; up 0.242; down and left 0.244 each", "s02_first_move",
     "[0.2419 0.271 0.2436 0.2436]"),
    ("agree to $5.6 \\times 10^{-17}$, and $V(\\text{start}) = 2.3506$", "s03_soft_vi",
     "largest difference 5.6e-17; V(start) = 2.3506 = log of the summed weights 2.3506"),
    ("$-3.917$ and $-3.723$ against $-4$", "s04_temperature", "V(start) -3.723"),
    ("At 0.3 it moves right with probability 0.809", "s04_temperature", "[0.06 0.809 0.066 0.066]"),
    ("within 0.001 of $\\log 4$", "s04_temperature", "entropy 1.385 of log 4 = 1.386"),
    ("$V(\\text{start})$ is 825.8", "s04_temperature", "V(start) 825.789"),
    ("The stable version gives $-3.9972$ and moves right", "s05_underflow",
     "stable True: V(start) = -3.9972; first move [0. 1. 0. 0.]"),
    ("with \\texttt{Probabilities contain NaN}", "s05_underflow", "fails: Probabilities contain NaN"),
    ("with two warnings and no error", "s05_underflow",
     "numpy warned ['divide by zero encountered in log', 'invalid value encountered in matmul']"),
    ("slip with probabilities 0.0243, 0.0053 and 0.0011", "s06_ice", "under the posterior 2.43e-02, 5.27e-03, 1.06e-03"),
    ("at $\\alpha = 0.3$, $3 \\times 10^{-8}$ and less", "s06_ice", "under the posterior 2.83e-08, 5.00e-09, 8.83e-10"),
    ("first move is right with probability 0.981 at $\\alpha = 0.3$", "s06_ice", "first move [0.001 0.981 0.009 0.009]"),
    ("exact inference values the start at $-3.275$, steps onto the ice with probability 1, and its policy's true "
     "expected return is $-7.942$", "s07_luck",
     "alpha 0.1: inference's soft value -3.275; it steps onto the ice with probability 1.000; its true expected return "
     "-7.942"),
    ("at $\\alpha = 0.3$, $-1.812$, 0.990 and $-7.957$", "s07_luck",
     "soft value -1.812; it steps onto the ice with probability 0.990; its true expected return -7.957"),
    ("the bound is 21.0 below the log-evidence", "s08_fixed", "gap 21.009; true return, exact -7.942 against fixed -6.000"),
    ("At 0.3, $-6.235$ against $-7.957$", "s08_fixed", "exact -7.957 against fixed -6.235"),
    ("At $\\alpha = 1$ the gap is 0.519, and the fixed-dynamics policy returns less, $-9.465$ against $-8.930$",
     "s08_fixed", "gap 0.519; true return, exact -8.930 against fixed -9.465"),
    ("for example $-2.865652$ for a move right from the cell after the start", "s09_sac",
     "s 6, a 1, s' 7: SAC target -2.865652, soft backup -2.865652"),
]


@pytest.mark.parametrize(("prose", "step", "output"), CLAIMS)
def test_claim(prose, step, output):
    assert prose in TEX, prose
    assert output in " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split()), output


def test_sac_targets_agree():
    lines = (OUT / "s09_sac.txt").read_text(encoding="utf8").splitlines()[1:]
    assert len(lines) == 4 and all(line.split("SAC target ")[1].split(",")[0] == line.split("soft backup ")[1]
                                   for line in lines)


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def test_alpha_figure_numbers():
    r = rows("alpha.csv")
    assert all(x["right"] > 0.999 for x in r if x["alpha"] <= 0.1) and "Below $\\alpha = 0.1$ the policy moves right" in TEX
    assert all(abs(x[k] - 0.25) < 0.01 for x in r if x["alpha"] > 3 for k in ("up", "right", "down", "left"))
    assert all(x["down"] == x["left"] for x in r) and "Down and left coincide" in TEX
    below = min(x["alpha"] for x in r if x["right"] < 0.5)
    above = max(x["alpha"] for x in r if x["right"] >= 0.5)
    assert above < 0.413 < below and "falls below one half at $\\alpha = 0.413$" in TEX


def test_slip_figure_numbers():
    r = {round(x["alpha"], 4): x["posterior"] for x in rows("slip.csv")}
    assert round(r[1.0], 4) == 0.0243 and round(r[10.0], 3) == 0.288 and "It is 0.0243 at $\\alpha = 1$ and 0.288 at 10" in TEX
    assert max(a for a, p in r.items() if p < 1e-30) == 0.0744 and min(a for a, p in r.items() if p >= 1e-30) > 0.0744
    assert "up to $\\alpha = 0.074$ it is below $10^{-30}$" in TEX


def test_returns_figure_numbers():
    r = rows("returns.csv")
    assert r[0]["alpha"] == 0.05 and r[0]["exact"] == -7.942 and r[0]["fixed"] == -6
    ahead = [x["alpha"] for x in r if x["fixed"] > x["exact"]]
    behind = [x["alpha"] for x in r if x["fixed"] < x["exact"]]
    assert max(ahead) < 0.55 < min(behind) and max(ahead) < min(behind) and "the curves cross at $\\alpha = 0.543$" in TEX
    assert abs(r[-1]["exact"] - r[-1]["fixed"]) < 0.01


def test_uniform_return_on_the_icy_grid():
    """The uniform policy's return, which both curves approach at high temperature."""
    import numpy as np
    names = {"__file__": str(HERE / "steps/s08_fixed.py")}
    exec((HERE / "steps/s08_fixed.py").read_text(encoding="utf8").rsplit("\n\n\n", 1)[0], names)
    P, R, start, _ = names["grid"](slip=0.3)
    uniform = names["evaluate"](P, R, [np.full((len(P), 4), 0.25)] * 10, start)
    assert abs(uniform - rows("returns.csv")[-1]["fixed"]) < 0.05


def test_hand_numbers_in_the_text():
    assert 4**6 == 4096 and "4\\,096 action sequences" in TEX
    assert round(math.exp(2), 1) == 7.4 and round(4060 / 16) == 254 and "there are 254 times as many" in TEX
    assert round(6 * math.log(4), 2) == 8.32 and "$6 \\log 4 = 8.32$" in TEX
    assert round(0.7**3, 3) == 0.343 and round(0.343 * -4 + 0.657 * -10, 3) == -7.942
    assert "$0.343 \\times (-4) + 0.657 \\times (-10) = -7.942$" in TEX
    assert math.exp(-4 / 0.001) == 0.0 and math.isinf(np_exp(4 / 0.001))


def np_exp(x):
    import numpy as np
    with np.errstate(over="ignore"):
        return float(np.exp(x))
