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
    ("A random player loses 37 games of 40 and fails; the solver draws all 40", "s01_acceptance",
     "random player : won 0, drawn 3, lost 37 of 40: FAIL"),
    ("the solver draws all 40 against itself and passes", "s01_acceptance",
     "the solver itself: won 0, drawn 40, lost 0 of 40: PASS"),
    ("The solver stores 3\\,033\\,075 positions", "s01_acceptance", "the solver stored 3,033,075 positions"),
    ("The empty board is worth 0, a draw.", "s01_acceptance", "the empty board is worth +0"),
    ("A random player scores 43\\% and 44\\%, a player that wins or blocks when it can 57\\% and 60\\%", "s02_referee",
     "random player : move accuracy 43% on random play, 44% on strong play"),
    ("A random player scores 43\\% and 44\\%, a player that wins or blocks when it can 57\\% and 60\\%", "s02_referee",
     "one-move lookahead: move accuracy 57% on random play, 60% on strong play"),
    ("about 1.8 in 4.5 on the first set", "s02_referee",
     "random play: 200 positions, 4.5 legal moves and 1.8 best moves on average"),
    ("22\\,534 weights", "s03_net", "22,534 parameters"),
    ("26\\% against 43\\%", "s03_net", "random net alone: move accuracy 26% on random play, 42% on strong play"),
    ("the winning column ties with a drawing one at 43 visits", "s04_search",
     "visits after 200: {0: 35, 1: 39, 2: 39, 3: 43, 4: 43}"),
    ("Random playouts give the win 159 visits of 200", "s04_search", "visits after 200: {0: 10, 1: 11, 2: 4, 3: 159, "
     "4: 15}"),
    ("Column 3 (arrow) is the only winning move, 0 and 4 draw, 1 and 2 lose", "s04_search",
     "the solver's values of the five columns: {0: 0, 1: -1, 2: -1, 3: 1, 4: 0}"),
    ("13 to 16", "s05_self_play", "first player won 13, second 16, drawn 31; 1119 positions, 60 distinct final boards"),
    ("rises from 44\\% to 77\\%", "s06_loop", "iteration 5: losses 0.247 1.140; raw accuracy 43% random, 44% strong"),
    ("rises from 44\\% to 77\\%", "s06_loop", "iteration 40: losses 0.121 0.895; raw accuracy 54% random, 77% strong; "
     "with search 72% strong; against the solver won 0, drawn 12, lost 28"),
    ("The value loss is 0.041 at iteration 20 and 0.170 at iteration 35", "s06_loop",
     "iteration 20: losses 0.041 0.764; raw accuracy 50% random, 55% strong; with search 63% strong"),
    ("The value loss is 0.041 at iteration 20 and 0.170 at iteration 35", "s06_loop", "iteration 35: losses 0.170"),
    ("14, 33, 30, 33, 12, 30, 15 and 28 losses", "s06_loop", "iteration 25: losses 0.082 0.819; raw accuracy 48% "
     "random, 59% strong; with search 81% strong; against the solver won 0, drawn 28, lost 12"),
    ("its value loss ends lower, 0.109 against 0.121", "s07_sign", "0.109 1.162 at 40; raw accuracy 30% random, 40% "
     "strong; acceptance: won 0, drawn 1, lost 39: FAIL"),
    ("The loop as built passes with 28 losses", "s07_sign", "acceptance: won 0, drawn 12, lost 28: PASS"),
    ("3 distinct final boards in 30 games, against 29 for the loop as built and 1 without search", "s08_noise_search",
     "no root noise: 3 distinct final boards in 30 self-play games; raw accuracy 53% random, 67% strong; with 50 "
     "simulations against the solver won 0, drawn 19, lost 21"),
    ("3 distinct final boards in 30 games, against 29 for the loop as built and 1 without search", "s08_noise_search",
     "as built : 29 distinct final boards"),
    ("The loop without search fails the test, 37 losses of 40", "s08_noise_search",
     "no search : 1 distinct final boards in 30 self-play games; raw accuracy 40% random, 46% strong; with 50 "
     "simulations against the solver won 0, drawn 3, lost 37"),
    ("scores 74\\% (", "s09_baselines", "playouts, 50 simulations: move accuracy 74% random, 69% strong"),
    ("the net 77\\%, playouts 69\\%, the random player 44\\%", "s09_baselines",
     "net alone : move accuracy 54% random, 77% strong; against the solver won 0, drawn 24, lost 16"),
    ("The three seeds end with 72\\% to 77\\% on the strong set alone, 72\\% to 80\\% with search, and 16 to 28 losses",
     "s10_seeds", "seed 1: iteration 40: raw accuracy 55% random, 76% strong; with search 80% strong; against the "
     "solver won 0, drawn 24, lost 16"),
    ("The three seeds end with 72\\% to 77\\% on the strong set alone", "s10_seeds",
     "seed 2: iteration 40: raw accuracy 64% random, 72% strong; with search 79% strong; against the solver won 0, "
     "drawn 23, lost 17"),
    ("beats its iteration 25 by 24 wins to 5, with 11 draws", "s10_seeds", "seed 0 in the arena, iteration 40 against "
     "25: won 24, drawn 11, lost 5; against the solver, iteration 25 lost 12 with 81% strong, iteration 40 lost 28 with "
     "72%"),
    ("17 wins to 8 and 33 losses to 28", "s10_seeds", "iteration 40 against 20: won 17, drawn 15, lost 8; against the "
     "solver, iteration 20 lost 33 with 63% strong"),
    ("score 80\\% and 82\\% on the strong set", "s11_budget", "10 simulations x 300 games an iteration: with 50 "
     "simulations, move accuracy 80% strong; against the solver won 0, drawn 25, lost 15"),
    ("score 80\\% and 82\\% on the strong set", "s11_budget", "25 simulations x 120 games an iteration: with 50 "
     "simulations, move accuracy 82% strong"),
    ("13 games of 16 are done, then nothing", "s12_batching",
     "4 threads, batch 4, no timeout : 13 of 16 games in 10.0 s; 3 threads still waiting"),
    ("at 3.84 positions a batch", "s12_batching", "3090 batches, 3.84 positions each"),
]
MEASURED = [  # the steps' printed timings, masked on rerun: the text quotes them as of our capture
    ("5.1 seconds for the 16 games against 2.2 for one thread", "s12_batching", "16 of 16 games in 2.2 s"),
    ("5.1 seconds for the 16 games against 2.2 for one thread", "s12_batching", "16 of 16 games in 5.1 s"),
]


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS + MEASURED)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split()), evidence


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_seed_figure_numbers():
    acc = rows("accuracy.csv")
    assert float(acc[0]["strong"]) == 0.475 and float(acc[-1]["strong"]) == 0.755
    assert float(acc[0]["random"]) == 0.34 and float(acc[-1]["random"]) == 0.55
    assert "rises from 47.5\\% after the first iteration to 75.5\\%, on the random set from 34\\% to 55\\%" in TEX
    record = rows("record.csv")
    assert [int(r["lost0"]) for r in record] == [14, 33, 30, 33, 12, 30, 15, 28]
    assert [int(r["lost2"]) for r in record][-1] == 17 and len(record) == 8


def test_baseline_figure_numbers():
    every = rows("baselines_all.csv")

    def col(player, key):
        return sorted(float(r[key]) for r in every if r["player"] == player)
    assert col("playouts", "random") == [0.705, 0.705, 0.74] and col("net", "random") == [0.535, 0.55, 0.645]
    assert "random playouts are best, 70.5\\% to 74\\%, and the net alone is worst, 53.5\\% to 64.5\\%" in TEX
    assert col("net", "strong") == [0.72, 0.755, 0.77] and col("playouts", "strong") == [0.69, 0.715, 0.735]
    assert "72\\% to 77\\% against 69\\% to 73.5\\%" in TEX
    assert [int(r["lost"]) for r in every if r["player"] == "net"] == [16, 14, 10]
    assert [int(r["lost"]) for r in every if r["player"] == "search"] == [28, 16, 17]
    assert sorted(int(r["lost"]) for r in every if r["player"] == "playouts") == [24, 29, 30]
    assert "16, 14 and 10, against 28, 16 and 17 with search and 24 to 30 for playouts" in TEX
    assert [float(r["strong"]) for r in every if r["player"] == "search"][1:] == [0.8, 0.79]


def test_test_time_figure_numbers():
    t = {int(r["simulations"]): float(r["strong"]) for r in rows("testtime.csv")}
    assert t[2] == 0.755 and t[200] == t[400] == t[800] == 0.835
    assert "from 75.5\\% at 2 simulations, about the net alone, to 83.5\\% at 200, and no further at 400 and 800" in TEX


def test_hand_numbers_in_the_text():
    assert 4_531_985_219_092 // 3_945_711 == 1_148_585
    assert 60 * 50 == 300 * 10 == 120 * 25 == 30 * 100 == 3000
    assert round(5 * 1119, -2) == 5600 and round(1119 / 60) == 19
    assert 20 - 3 == 17  # empty cells after three moves
