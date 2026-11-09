"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("A network of 6\\,026 weights", "s01_net", "parameters: 6026"),
    ("then plays a move worse than the best in 18\\% of our test positions; with 50 simulations of search guided by it, "
     "in 9\\%", "s07_compare", "raw net 18% (0, 91, 9)"),
    ("with random playouts and the same 50 simulations, in 26\\%", "s07_compare", "playouts, 50 simulations 26%"),
    ("58\\% wrong", "s09_noise", "neither : final positions of 40 games, 1 distinct; wrong in 58% raw"),
    ("from 0.147 to 0.182", "s01_net", "{1: 0.147, 2: 0.162, 3: 0.174, 5: 0.182, 6: 0.17, 7: 0.166}"),
    ("the drawing corner 2 leads with 54 visits", "s02_puct", "{1: 32, 2: 54, 3: 26, 5: 27, 6: 31, 7: 29}"),
    ("so $-0.05$ to $-0.11$ for O", "s02_puct", "1:N1,Q-0.11 2:N1,Q-0.10 3:N1,Q-0.10 5:N1,Q-0.08 6:N1,Q-0.07"),
    ("30\\% against 27\\% at 25 simulations, 7\\% against 8\\% at 400", "s03_random_net",
     "25 simulations: a worse move than the best in 30% with the random net, 27% with playouts"),
    ("30\\% against 27\\% at 25 simulations, 7\\% against 8\\% at 400", "s03_random_net",
     "400 simulations: a worse move than the best in 7% with the random net, 8% with playouts"),
    ("X wins 8, O 2, and 10 are drawn", "s04_self_play", "X won 8, O 2, drawn 10"),
    ("50\\% wrong before, 59\\% after", "s05_train", "before training: raw net wrong in 50%"),
    ("50\\% wrong before, 59\\% after", "s05_train", "300 updates: value loss 0.441, policy loss 1.601; raw net wrong in 59%"),
    ("The policy loss falls from 2.08 to 1.60", "s05_train", "100 updates: value loss 0.490, policy loss 2.084"),
    ("the raw net goes from 36\\% wrong to 18\\%, the net with search from 26\\% to 9\\%", "s06_loop",
     "iteration 1: losses 0.189 1.258; wrong in 36% raw, 26% with 50 simulations"),
    ("the raw net goes from 36\\% wrong to 18\\%, the net with search from 26\\% to 9\\%", "s06_loop",
     "iteration 20: losses 0.059 0.888; wrong in 18% raw, 9% with 50 simulations"),
    ("the raw net loses 9 games, the net with search 12", "s07_compare", "net + 50 simulations 9% (0, 88, 12)"),
    ("playouts in 26\\% at the same budget and 7\\% at eight times it", "s07_compare", "playouts, 400 simulations 7%"),
    ("on 77 positions of 100 with a random net and 50 simulations, on 95 with the trained net, and on 99 with 400",
     "s08_improve", "trained net, 400 simulations: expected value +0.152 under the prior, +0.476 under the visits; "
     "better on 99, worse on 1 of 100"),
    ("The best possible is $+0.560$", "s08_improve", "the best move's value, on average: +0.560"),
    ("from $-0.275$ to $+0.063$", "s08_improve", "random net, 50 simulations: expected value -0.275 under the prior, "
     "+0.063 under the visits; better on 77"),
    ("$+0.384$ at 50 simulations", "s08_improve", "+0.384 under the visits; better on 95, worse on 5 of 100"),
    ("40 games end in 15 different positions, and the raw net is wrong in 18\\%", "s09_noise",
     "noise and sampling: final positions of 40 games, 15 distinct; wrong in 18% raw, 9% with search"),
    ("Without noise 6 and 38\\%; without sampling 3 and 46\\%", "s09_noise",
     "no noise : final positions of 40 games, 6 distinct; wrong in 38% raw"),
    ("Without noise 6 and 38\\%; without sampling 3 and 46\\%", "s09_noise",
     "no sampling : final positions of 40 games, 3 distinct; wrong in 46% raw"),
]


def output(name):
    return " ".join((OUT / f"{name}.txt").read_text(encoding="utf8").split())


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def test_the_five_seeds():
    rows = {r["player"]: r for r in table("players.csv")}
    quoted = {"net + 50": ("0.09", "0.03", "0.17"), "playouts 50": ("0.25", "0.19", "0.28"),
              "playouts 400": ("0.05", "0.04", "0.07"), "raw net": ("0.18", "0.15", "0.26")}
    for player, (median, lo, hi) in quoted.items():
        assert (rows[player]["median"], rows[player]["lo"], rows[player]["hi"]) == (median, lo, hi), player
    assert "9\\% (3 to 17\\%), beats playouts at the same budget, 25\\% (19 to 28\\%)" in TEX
    assert "5\\% (4 to 7\\%)" in TEX and "raw net is wrong in 15 to 26\\%" in TEX and "3 to 17\\%" in TEX
    loop = table("loop.csv")
    gaps = [float(r["raw"]) - float(r["search"]) for r in loop]
    assert round(min(gaps), 2) == 0.09 and round(max(gaps), 2) == 0.22 and "by 9 to 22 points of the median" in TEX


def test_failure_numbers_come_from_the_exercises():
    for text in ("87\\%", "100\\%", "from 0.214 to 0.158", "from 1.265 to 0.772", "0.888", "36\\% of decided test "
                 "positions against 86\\%", "47\\% of the test positions raw and 39\\% with search"):
        assert text in TEX, text
