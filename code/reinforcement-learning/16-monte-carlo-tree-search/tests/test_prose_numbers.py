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
    ("the solver stores 4\\,804 positions", "s01_solve", "value 0 for the first player, 4804 positions solved"),
    ("O must take a corner; any edge loses", "s01_solve", "{1: -1, 2: 0, 3: -1, 5: -1, 6: 0, 7: -1}"),
    ("from 46\\% of positions to 15\\%", "s02_flat", "10 playouts per position: a worse move than the best in 46%"),
    ("from 46\\% of positions to 15\\%", "s02_flat", "1000 playouts per position: a worse move than the best in 15%"),
    ("still plays a worse move in 17\\% of the positions", "s03_limit", "limit: a worse move than the best in 17%"),
    ("$+0.522$ against $+0.467$", "s03_limit", "move 0: solver +1; against random play +0.467"),
    ("$+0.522$ against $+0.467$", "s03_limit", "move 4: solver +0; against random play +0.522"),
    ("the two drawing corners have 290 and 277 visits, the four losing moves 78 to 140", "s05_search",
     "move 2: solver +0; visits 290"),
    ("the two drawing corners have 290 and 277 visits, the four losing moves 78 to 140", "s05_search",
     "move 7: solver -1; visits 78"),
    ("wrong in 42\\%, 21\\% and 0\\% at 10, 100 and 1\\,000 iterations", "s05_search",
     "MCTS, 10 iterations: a worse move than the best in 42%"),
    ("wrong in 42\\%, 21\\% and 0\\% at 10, 100 and 1\\,000 iterations", "s05_search",
     "MCTS, 1000 iterations: a worse move than the best in 0%"),
    ("0.445 and 0.439 for the drawing corners, 0.237 to 0.346", "s05_search", "visits 140, mean result 0.346"),
    ("wins 75 games at 10 iterations and 93 or more from 100 on", "s06_games",
     "MCTS 1000 iterations against random: won 93"),
    ("its losses fall from 74 to 29 to 1", "s06_games", "MCTS 100 iterations against solver: won 0, drew 71, lost 29"),
    ("the solver stores 3\\,033\\,075 positions", "s07_four", "3033075 positions solved"),
    ("only the edge columns lose as a first move", "s07_four", "first moves {0: -1, 1: 0, 2: 0, 3: 0, 4: -1}"),
    ("plays a worse move in 25\\% of the positions", "s08_constant", "c = 0.00, 1000 iterations: a worse move than the "
     "best in 25%"),
    ("it takes 995 visits of 1\\,000", "s08_constant", "visits 1:1 2:1 3:995 5:1 6:1 7:1"),
    ("From 0.5 to 3 it is wrong in 0 to 4\\%", "s08_constant", "c = 3.00, 1000 iterations: a worse move than the best in 4%"),
    ("random playouts score it $-0.47$", "s09_trap", "3:-0.47"),
    ("column 1 in eight runs of nine, column 4 in the last", "s09_trap", "plays [1, 1, 4]; the win 3 on 0"),
    ("column 1 in eight runs of nine, column 4 in the last", "s09_trap", "10000 iterations, 3 seeds: plays [1, 1, 1]"),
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


def test_visits_figure_matches_the_step():
    rows = {int(r["move"]): r for r in table("visits.csv")}
    assert int(rows[2]["visits"]) == 290 and int(rows[6]["visits"]) == 277
    assert int(rows[2]["draws"]) == 290 and int(rows[1]["losses"]) == 140
    assert int(rows[2]["visits"]) + int(rows[6]["visits"]) > 500  # "more than half of the visits"


def test_error_figure():
    rows = table("error.csv")
    last = rows[-1]
    assert int(last["playouts"]) == 3000 and float(last["ttt_mcts"]) == 0.0  # "UCT reaches 0 by 3,000"
    assert all(float(r["four_flat"]) >= 0.25 and float(r["four_mcts"]) >= 0.25 for r in rows)  # "neither below a quarter"
    assert "neither falls below a quarter within 3\\,000 playouts" in TEX


def test_four_in_a_row_moves_without_a_trend():
    rows = table("error.csv")[1:]
    jumps = [abs(float(b[k]) - float(a[k])) for k in ("four_flat", "four_mcts") for a, b in zip(rows, rows[1:], strict=False)]
    assert round(max(jumps), 3) == 0.15
    assert "go up and down by as much as 15 points between neighbouring budgets" in TEX
