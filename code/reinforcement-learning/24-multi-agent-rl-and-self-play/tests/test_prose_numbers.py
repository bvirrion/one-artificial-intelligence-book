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
    ("one plays rock 93\\% of the time and the other scissors 99\\%", "s02_gradient",
     "step 100,000: row plays [0.93 0.014 0.056], column [0.003 0.007 0.99 ], exploitability 1.856"),
    ("would take 1.86 points a round between them", "s02_gradient", "exploitability 1.856"),
    ("the pair sits within 0.01 of the right answer", "s03_average", "of the averages 0.0100"),
    ("Against $(0.4, 0.3, 0.3)$ paper earns 0.1", "s01_rps", "against [0.4 0.3 0.3]: best response paper earns +0.100"),
    ("The uniform pair has exploitability 0, pure rock for both has 2", "s01_rps", "both play [1. 0. 0.]: exploitability 2.000"),
    ("with exploitability 0.274, and drift outward: 0.641 at step 10\\,000, 1.856 at step 100\\,000", "s02_gradient",
     "step 10,000: row plays [0.606 0.099 0.296], column [0.581 0.169 0.25 ], exploitability 0.641"),
    ("with exploitability 0.274", "s02_gradient", "step 0: row plays [0.315 0.277 0.408], column [0.349 0.254 0.397], "
     "exploitability 0.274"),
    ("The averages reach an exploitability of 0.0045 by step 1\\,000", "s03_average",
     "step 1,000: exploitability of the last policies 0.340, of the averages 0.0045"),
    ("The average of the same run is at 0.0100", "s03_average",
     "step 100,000: exploitability of the last policies 1.856, of the averages 0.0100"),
    ("0.1400, 0.0420, 0.0134 and 0.0042 on rock-paper-scissors", "s04_fictitious",
     "rock-paper-scissors, fictitious play, step 100,000: exploitability 0.0042"),
    ("0.1400, 0.0420, 0.0134", "s04_fictitious", "step 10,000: exploitability 0.0134"),
    ("$(0.25, 0.5, 0.25)$, both of value 0, with exploitability 0", "s05_lp",
     "biased variant: linear programme p = [0.25 0.5 0.25], q = [0.25 0.5 0.25], value +0.0000, exploitability 0.0000"),
    ("every generation wins 0.91 to 0.96 of its games against the one before; exploitability never falls below 1.73",
     "s06_self_play", "generation 2: plays [0.035 0.954 0.011]; wins 0.91 against the last"),
    ("exploitability moves between 1.73 and 3.73", "s06_self_play", "exploitability 3.73"),
    ("Generation 4 scores $+0.36$ on average against its panel", "s06_self_play",
     "generation 4: plays [0.977 0.009 0.014]; wins 0.94 against the last, scores +0.36 against all earlier ones"),
    ("Betting half the time has exploitability 0.5417", "s07_kuhn",
     "both players bet half the time: value +0.1250, exploitability 0.5417"),
    ("guarantees the first player $-0.0556$", "s07_kuhn", "alpha = 0.333: guaranteed -0.0556"),
    ("betting only the king guarantees $-0.1667$", "s07_kuhn",
     "bet only the king, call half the time with the queen: guaranteed -0.1667"),
    ("falls from 0.1002 at 10 iterations to 0.0034 at 10\\,000, with value $-0.0555$; the current strategy is still at "
     "0.1667", "s08_cfr", "iteration 10,000: exploitability of the current strategy 0.1667, of the average 0.0034"),
    ("from 0.1002 at 10 iterations", "s08_cfr", "iteration 10: exploitability of the current strategy 0.0700, of the "
     "average 0.1002"),
    ("The average bluffs the jack 0.208, bets the king 0.613, and calls with the queen 0.551", "s08_cfr",
     "first player: bets the jack 0.208, the king 0.613 (3 x 0.204), calls with the queen 0.551 (0.208 + 1/3 = 0.541)"),
    ("At $k = -30$, 3 runs end on the middle; at $k = -100$, 49 do", "s09_independent",
     "k = -100, 100 runs: optimal 51, middle 49, mismatched 0; in those, agent A's values average [-15.3 2. -18.6]"),
    ("At $k = -30$, 3 runs", "s09_independent", "k = -30, 100 runs: optimal 97, middle 3"),
    ("starts at $-30$ in every run and moves to $+10$ in the runs that coordinate and to 0 in the 49", "s10_moving_target",
     "play 2000: A's expected target, best outer action +0.0 and middle +2.0 in the 49 runs that end in the middle; "
     "+10.0 and +0.0 in the others"),
    ("all 100 runs end on an optimal joint action, at $k = -30$ and at $k = -100$", "s11_joint",
     "k = -100, 100 runs, one table over joint actions: optimal 100, middle 0, mismatched 0"),
    ("The full game's equilibrium uses 33 of 200 strategies", "s12_psro",
     "200 strategies; the full game's equilibrium uses 33 of them"),
    ("Self-play cycles among 17 strategies at exploitability 8.224 after 119 iterations", "s12_psro",
     "8.224 (17 distinct) at 119"),
    ("the uniform mixture reaches 0.624 from 29", "s12_psro", "0.624 (29 distinct) at 119"),
    ("an exact equilibrium of the full game at iteration 45, from 46 strategies", "s12_psro",
     "an exact equilibrium of the full game at iteration 45, from 46 strategies"),
]


@pytest.mark.parametrize(("prose", "step", "output"), CLAIMS)
def test_claim(prose, step, output):
    assert prose in TEX, prose
    assert output in " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split()), output


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_simplex_figure_numbers():
    last = rows("simplex_average.csv")[-1]
    assert int(last["step"]) == 30000 and "at $(0.33, 0.34, 0.331)$ by step 30\\,000" in TEX


def test_exploit_figure_numbers():
    rps = {int(x["step"]): x for x in rows("exploit_rps.csv")}
    assert abs(float(rps[100000]["fictitious"]) - 0.0042) < 5e-5
    assert "fictitious play's to 0.0042 at 100\\,000 steps and CFR's to 0.0034 at 10\\,000" in TEX
    kuhn = {int(x["iteration"]): float(x["average"]) for x in rows("exploit_kuhn.csv")}
    assert abs(kuhn[10000] - 0.0034) < 5e-5


def test_coordination_figure_numbers():
    r = {int(x["k"]): x for x in rows("coordination.csv")}
    assert r[0]["independent_optimal"] == "100" and r[-100]["independent_optimal"] == "51"
    assert all(x["joint_optimal"] == "100" for x in r.values())
    assert "in 100 runs at $k = 0$ and in 51 at $k = -100$" in TEX


def test_psro_figure_numbers():
    r = rows("psro.csv")
    first_zero = next(int(x["iteration"]) for x in r if float(x["nash"]) <= 1e-3)
    assert first_zero == 45 and "reaches it at iteration 45 and stays" in TEX
    assert all(float(x["nash"]) <= 1e-3 for x in r[45:])


def test_hand_numbers():
    assert round(0.93, 2) == 0.93 and 10 - (-30) == 40 and "moves by 40 points" in TEX
    assert round(3 * 0.204, 3) == 0.612 and "$0.208 + 1/3 = 0.541$" in TEX
    assert round(-1 / 18, 4) == -0.0556
