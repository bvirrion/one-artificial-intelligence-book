"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("with a Bellman loss of 0.000, balances the pole for 9.5 steps where the logger managed 500", "s08_reveal",
     "expert (log mean 500.0): cloning 500.0, naive 9.5"),
    ("with a Bellman loss of 0.000", "s05_naive", "expert, seed 0: last Bellman loss 0.000"),
    ("The random log holds 456 short episodes, each ending in a fall", "s02_logs",
     "random (noise 1.0): 456 episodes, 10,016 transitions, 456 terminal"),
    ("the medium log 63 episodes with returns from 77 to 220 in their middle half", "s02_logs",
     "medium (noise 0.5): 63 episodes, 10,116 transitions, 62 terminal; return mean 160.6, quartiles 77 / 111 / 220"),
    ("the expert log 20 episodes of 500 steps and not one fall", "s02_logs",
     "expert (noise 0.05): 20 episodes, 10,000 transitions, 0 terminal; return mean 500.0"),
    ("its pole never leans past 0.093 rad; a fall needs 0.209", "s03_audit",
     "expert: right pushes 0.501; terminal 0.0000; leaning past 0.1 rad 0.0000, at most 0.093"),
    ("a fall needs 0.209", "s03_audit", "leaning past 0.1 rad 0.2875, at most 0.209"),
    ("Cloning matches 0.513, 0.739 and 0.938 of the logged pushes", "s04_clone",
     "expert: behavioural cloning agrees with the logged push on 0.938 of the log"),
    ("0.513, 0.739", "s04_clone", "medium: behavioural cloning agrees with the logged push on 0.739 of the log"),
    ("0.513", "s04_clone", "random: behavioural cloning agrees with the logged push on 0.513 of the log"),
    ("the Bellman loss falls to 0.000 and 0.001", "s05_naive", "expert, seed 1: last Bellman loss 0.001"),
    ("The Q-values sit between 25.9 and 35.3 everywhere", "s05_naive", "Q at logged pushes 25.9"),
    ("between 25.9 and 35.3", "s05_naive", "at the start 35.3"),
    ("values the logged pushes about 1.3 to 2.1 above the others", "s06_cql",
     "expert, CQL alpha 1: Bellman loss 0.214; Q at logged pushes 27.3, at the others 26.0"),
    ("1.3 to 2.1 above", "s06_cql", "expert, CQL alpha 5: Bellman loss 0.577; Q at logged pushes 27.8, at the others 25.7"),
    ("agrees with cloning on 0.967 and 0.983 of the log's states", "s06_cql", "with cloning 0.967"),
    ("matches cloning's on 0.983 of the expert log's states and 0.897 of the medium log's", "s06_cql",
     "medium, CQL alpha 5: Bellman loss 0.856; Q at logged pushes 28.9, at the others 28.3, at the start 30.1; agrees "
     "with the log 0.692, with cloning 0.897"),
    ("every estimate is impossible, 328.0 to 679.9, and the rule falls back on CQL 5", "s07_select",
     "random: FQE estimates naive 328.0, CQL 1 379.0, CQL 5 679.9; credible: 0; chosen: CQL 5"),
    ("all three are credible and CQL 1 leads by 0.3", "s07_select",
     "medium: FQE estimates naive 95.8, CQL 1 98.2, CQL 5 97.9; credible: 3; chosen: CQL 1"),
    ("the naive method's 203.6 is impossible, and CQL 5 is chosen", "s07_select",
     "expert: FQE estimates naive 203.6, CQL 1 92.8, CQL 5 96.4; credible: 2; chosen: CQL 5"),
    ("268.4 against a log mean of 22.0, 390.2 against 160.6, and 500.0 against 500.0", "s08_reveal",
     "random (log mean 22.0): cloning 12.1, naive 269.4, CQL 1 211.7, CQL 5 268.4; chosen CQL 5; acceptance test passed"),
    ("390.2 against 160.6", "s08_reveal",
     "medium (log mean 160.6): cloning 500.0, naive 167.2, CQL 1 390.2, CQL 5 441.0; chosen CQL 1; acceptance test passed"),
    ("500.0 against 500.0", "s08_reveal", "chosen CQL 5; acceptance test passed"),
    ("Cloning is the worst method on the random log, 12.1 against the log's own 22.0", "s08_reveal", "cloning 12.1"),
    ("the naive method does well on the random log, 269.4", "s08_reveal", "naive 269.4"),
    ("at 167.2 against 160.6, would have passed it", "s08_reveal", "naive 167.2"),
    ("Every own-Q gap is negative, $-52.4$ to $-72.0$, except the naive method's on the expert log, $+24.1$",
     "s09_gap", "expert: naive truth 9.1, gap +24.1 own, +194.5 FQE; CQL 1 truth 99.3, gap -72.0 own, -6.6 FQE"),
    ("$-52.4$", "s09_gap", "medium: naive truth 81.3, gap -52.4 own, +14.5 FQE"),
    ("FQE's gaps are within 7 of zero for CQL on the medium and expert logs", "s09_gap",
     "CQL 1 truth 97.0, gap -68.2 own, +1.2 FQE; CQL 5 truth 98.6, gap -68.5 own, -0.7 FQE"),
    ("within 7 of zero", "s09_gap", "CQL 5 truth 99.3, gap -71.3 own, -3.0 FQE"),
    ("The right choice passes at 500.0; $\\alpha = 0$ fails at 9.5, and the shuffled log's policy fails at 17.8",
     "s10_mutants", "expert log, chosen naive, alpha 0: true return 9.5; acceptance test FAILED"),
    ("fails at 17.8", "s10_mutants", "expert log, chosen CQL 5, actions shuffled: true return 17.8; acceptance test FAILED"),
    ("passes at 500.0", "s10_mutants", "expert log, chosen CQL 5: true return 500.0; acceptance test passed"),
    ("Naive fitted Q values the untried pairs at 0.00 and the tried ones at $-1.27$ on average", "s11_maze",
     "naive fitted Q: 30 steps; mean Q at tried pairs -1.27, at untried pairs 0.00"),
    ("CQL takes the shortest path, 12 steps", "s11_maze", "CQL alpha 1: 12 steps (shortest path 12)"),
    ("at the centre the log turns down 57 times and right 23 times", "s11_maze",
     "centre counts up 4, right 23, down 57, left 0"),
    ("No episode from the top left reaches the goal", "s11_maze", "0 of 60 from the top left, 20 of 20 from the centre"),
    ("Our Q-values stayed between 16.6 and 35.3", "s06_cql",
     "random, CQL alpha 5: Bellman loss 2.065; Q at logged pushes 16.6"),
]


@pytest.mark.parametrize(("prose", "step", "output"), CLAIMS)
def test_claim(prose, step, output):
    assert prose in TEX, prose
    assert output in " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split()), output


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_logs_figure_numbers():
    r = rows("logs.csv")
    assert float(r[0]["random"]) + float(r[1]["random"]) > 0.95 and float(r[7]["expert"]) == 1
    assert float(r[0]["medium"]) > 0 and float(r[7]["medium"]) > 0
    assert "almost all end before 50 steps" in TEX and "spreads from under 25 to 500" in TEX


def test_maze_figure_numbers():
    clone, cql = rows("maze_clone.csv"), rows("maze_cql.csv")
    goal = ("6", "0")  # bottom right, with the rows drawn from the top
    assert (clone[-1]["col"], clone[-1]["row"]) == ("0", "0") and "to the empty corner" in TEX
    assert (cql[-1]["col"], cql[-1]["row"]) == goal and len(cql) == 13 and "goal in 12 steps" in TEX
    visits = {(x["col"], x["row"]): int(x["visits"]) for x in rows("maze_counts.csv")}
    assert visits["0", "0"] == 880 and sorted(visits.values())[-2] < 90 and "holds 880" in TEX


def test_reveal_figure_numbers():
    def get(name, log):
        x = next(r for r in rows(f"reveal_{name}.csv") if r["log"] == log)
        mean = float(x["mean"])
        return round(mean, 1), round(mean - float(x["below"]), 1), round(mean + float(x["above"]), 1)

    assert get("cql5", "medium")[0] == 488.2 and get("cql1", "medium") == (423.9, 236.9, 500.0)
    assert get("naive", "medium")[1:] == (146.3, 477.6)
    assert "CQL 5 averages 488.2 on the medium log and CQL 1 423.9, from 236.9 to 500" in TEX
    assert "ranges from 146.3 to 477.6" in TEX and "488.2 against 423.9" in TEX


def test_gap_figure_numbers():
    expert = [r for r in rows("gap_naive.csv") if r["log"] == "expert"]
    own, truth = [float(r["own"]) for r in expert], [float(r["truth"]) for r in expert]
    assert all(o > t for o, t in zip(own, truth, strict=True)) and (round(min(own), 1), round(max(own), 1)) == (31.2, 96.9)
    assert (round(min(truth), 1), round(max(truth), 1)) == (8.8, 9.1)
    others = [r for m in ("naive", "cql1", "cql5") for r in rows(f"gap_{m}.csv") if (m, r["log"]) != ("naive", "expert")]
    assert all(float(r["own"]) < float(r["truth"]) for r in others)
    assert "estimates from 31.2 to 96.9 for policies that earn 8.8 to 9.1" in TEX


def test_hand_numbers():
    assert round(1 / (1 - 0.99)) == 100 and "$1/(1-\\gamma) = 100$" in TEX
    assert round(98.2 - 97.9, 1) == 0.3 and round(27.3 - 26.0, 1) == 1.3 and round(27.8 - 25.7, 1) == 2.1
    assert np.allclose([1 - n / 2 for n in (1.0, 0.5, 0.05)], [0.5, 0.75, 0.975])
    assert 3000 // 100 == 30 and "30 exact backups" in TEX
