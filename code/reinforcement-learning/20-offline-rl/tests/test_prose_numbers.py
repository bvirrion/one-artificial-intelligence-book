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
    ("6\\,312 transitions, a mean return of $-31.6$, the goal in 103 episodes of 200", "s01_log",
     "6,312 transitions from 200 episodes; mean return -31.6, reached the goal in 103"),
    ("Of the 76 pairs of a free cell and a move, the log holds 36, none of them up or left", "s01_log",
     "pairs (s, a) seen: 36 of 76; per move up, right, down, left: [ 0 18 18 0]"),
    ("97 of its 200 episodes end at the 50-step limit", "s01_log", "reached the goal in 103"),
    ("The fit is exact on the log, with a residual of 0. Its greedy policy returns $-50$", "s02_fitted_q",
     "mean squared Bellman residual on the log 0.00e+00; greedy return -50"),
    ("the optimal one returns $-8$, and the logger $-31.6$ on average", "s02_fitted_q",
     "optimal policy: greedy return -8; the logger's mean -31.6"),
    ("too high by 5.01 on unseen pairs and by 3.75 on seen ones", "s03_unseen",
     "cost of 1 a step: Q - true Q on seen pairs +3.75, on unseen pairs +5.01; greedy return -50.00 against -8.00"),
    ("six times out of six", "s03_unseen", "first moves: (0, 0) U; (0, 0) U; (0, 0) U; (0, 0) U; (0, 0) U; (0, 0) U"),
    ("the errors have the other sign, $-0.79$ and $-0.15$, and the greedy policy reaches the goal", "s03_unseen",
     "reward of 1 at the goal: Q - true Q on seen pairs -0.15, on unseen pairs -0.79; greedy return 1.00 against 1.00"),
    ("Without a threshold, $-50$ and a Q of 0.00 at the start", "s04_constraint",
     "moves tried at least 0 times: greedy return -50; Q at the start 0.00 against a true -6.73"),
    ("With 1 or 30, the optimal $-8$ and a Q of $-6.73$", "s04_constraint",
     "moves tried at least 30 times: greedy return -8; Q at the start -6.73 against a true -6.73"),
    ("With 100, $-50$ again", "s04_constraint", "moves tried at least 100 times: greedy return -50"),
    ("drop the rarely logged action from 1.2 to 0.75", "s05_cql", "one state, alpha 0.05: Q [1.05 0.75]"),
    ("$\\alpha$ from 0.1 to 3 gives the optimal $-8$", "s05_cql",
     "CQL, alpha 3.0: greedy return -8; Q at the start -11.37 against a true -6.73; unseen moves, mean Q -17.2"),
    ("10 and 100 return $-50$", "s05_cql", "CQL, alpha 100.0: greedy return -50; Q at the start -10.60"),
    ("at $-13.1$ to $-18.0$ on average", "s05_cql", "CQL, alpha 0.1: greedy return -8; Q at the start -6.98 against a "
     "true -6.73; unseen moves, mean Q -13.1"),
    ("at $-13.1$ to $-18.0$ on average", "s05_cql", "CQL, alpha 10.0: greedy return -50; Q at the start -13.93 against "
     "a true -6.73; unseen moves, mean Q -18.0"),
    ("from 39\\% coverage on", "s06_coverage", "0.0 10 39% -50 -8 -8"),
    ("95\\% and 96\\% are not enough", "s06_coverage", "0.3 50 95% -50 -8 -8"),
    ("95\\% and 96\\% are not enough", "s06_coverage", "0.1 200 96% -50 -8 -8"),
    ("fitted Q-iteration needs 99\\% or more", "s06_coverage", "1.0 50 99% -8 -8 -8"),
    ("10\\,000 transitions, none terminal", "s07_deep",
     "CartPole log: 10,000 transitions, 0 of them terminal; every episode lasts 500 steps"),
    ("Offline DQN returns 9.5, 9.2 and 9.5", "s07_deep", "offline DQN, seed 1: last loss 717.95; mean Q on the log "
     "1717.2; return 9.2"),
    ("Its mean Q on the log is 380.7, 1\\,717.2 and 1\\,415.5", "s07_deep", "offline DQN, seed 0: last loss 3.79; mean "
     "Q on the log 380.7; return 9.5"),
    ("Its mean Q on the log is 380.7, 1\\,717.2 and 1\\,415.5", "s07_deep", "mean Q on the log 1415.5; return 9.5"),
    ("with a mean Q on the log of 41.8 to 42.1", "s08_deep_cql", "seed 0: CQL (alpha 1) mean Q on the log 42.1, "
     "return 500.0; behavioural cloning, return 500.0"),
    ("with a mean Q on the log of 41.8 to 42.1", "s08_deep_cql", "seed 2: CQL (alpha 1) mean Q on the log 41.8, "
     "return 500.0; behavioural cloning, return 500.0"),
    ("the spread of a batch's estimate is 14.60 for the ordinary estimator and 3.56 per decision, around a true value "
     "of $-7.30$", "s09_importance", "horizon 16: true -7.30; ordinary IS mean -7.90, std 14.60; per-decision mean "
     "-7.29, std 3.56"),
    ("$-7.90$ against $-7.30$", "s09_importance", "ordinary IS mean -7.90"),
    ("fitted Q-iteration rates its own policy at $-6.03$, FQE agrees, and the truth is $-18.46$: its path takes 43 "
     "steps off the data", "s10_choose", "fitted Q : true -18.46; own Q -6.03; FQE -6.03; per-decision IS -4.62 +- "
     "1.06; steps off the data 43"),
    ("its estimates of the good policies sit near $-4.6$, of the bad one at $-4.62$", "s10_choose",
     "CQL alpha 1 : true -6.73; own Q -8.16; FQE -6.73; per-decision IS -4.64 +- 0.73; steps off the data 0"),
    ("one candidate's estimate is $-92.79 \\pm 86.02$", "s10_choose", "CQL alpha 10 : true -18.46; own Q -11.87; FQE "
     "-20.00; per-decision IS -92.79 +- 86.02; steps off the data 0"),
    ("chooses a policy worth $-18.46$ on three logs of five", "s10_choose",
     "own Q : -18.46 -6.73 -6.73 -18.46 -18.46"),
    ("chooses a policy worth $-18.46$ on three logs of five", "s10_choose", "FQE : -18.46 -6.73 -6.73 -18.46 -18.46"),
    ("chooses a policy worth $-18.46$ on three logs of five", "s10_choose",
     "per-decision IS : -18.46 -6.73 -6.73 -18.46 -18.46"),
    ("FQE on the policies that stay on the data picks the best, $-6.73$, on all five", "s10_choose",
     "FQE, on the data only : -6.73 -6.73 -6.73 -6.73 -6.73"),
]


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split()), evidence


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_coverage_figure_numbers():
    r = rows("coverage.csv")
    fails = [x for x in r if float(x["fitted"]) < -8]
    assert len(r) == 100 and len(fails) == 74 and max(float(x["coverage"]) for x in fails) == 0.9868
    full = [x for x in r if float(x["coverage"]) == 1.0]
    assert len(full) == 20 and all(float(x["fitted"]) == -8 for x in full)
    assert sum(float(x["fitted"]) == -8 and float(x["coverage"]) < 1 for x in r) == 6
    assert min(float(x["coverage"]) for x in r if float(x["fitted"]) == -8) == 0.9342
    assert "and six between 93.4\\% and 98.7\\%" in TEX
    assert all(float(x["constrained"]) == -8 and float(x["cql"]) == -8 for x in r)
    assert "fails on 74 of them, including logs that cover 98.7\\%" in TEX and "on all 20 logs with full coverage" in TEX


def test_deep_figure_numbers():
    dqn, cql = rows("deep_dqn.csv"), rows("deep_cql.csv")
    q = {int(x["updates"]): float(x["mean_q"]) for x in dqn}
    assert q[3000] < 100 < q[3500] and q[5000] == 1415 and all(float(x["ret_hi"]) <= 9.5 for x in dqn)
    assert all(float(x["mean_q"]) < 100 for x in cql) and float(cql[-1]["mean_q"]) == 41.87
    assert all(float(x["ret"]) == 500 for x in cql) and float(cql[0]["ret_lo"]) < 500
    assert all(float(x["ret_lo"]) == 500 for x in cql[1:])
    assert "after about 3\\,500 updates and reaches 1\\,415" in TEX and "41.9 at 5\\,000 updates" in TEX


def test_importance_figure_numbers():
    r = {int(x["horizon"]): x for x in rows("importance.csv")}
    assert round(float(r[1]["ordinary_sd"]), 2) == round(float(r[1]["per_decision_sd"]), 2) == 0.10
    assert round(float(r[8]["ordinary_sd"]), 2) == 12.26 and round(float(r[20]["ordinary_sd"]), 2) == 14.60
    assert round(float(r[8]["per_decision_sd"]), 2) == 3.13 and round(float(r[20]["per_decision_sd"]), 2) == 3.56
    assert "The ordinary estimate reaches 12.26 at 8 steps and 14.60 at 20; the per-decision one 3.13 and 3.56" in TEX


def test_hand_numbers_in_the_text():
    assert 76 - 36 == 40 and 4 * 19 == 76 and 200 - 103 == 97
    assert round((0.925 / 0.425) ** 8) == 504 and "\\approx 504" in TEX
    assert round(1 / (1 - 0.99)) == 100 and round(1717.2 / 100) == 17
    to_go = sum((1 - 0.99 ** (500 - t)) / 0.01 for t in range(500)) / 500
    assert round(to_go, 1) == 80.3 and "80.3 on average" in TEX
    assert round(3.56 / 14.60, 2) == 0.24 and round(1 / 0.475, 1) == 2.1 and round(1 / 0.025) == 40
    assert math.isclose(0.025, 0.1 / 4)
    assert round(14.60 / 200 ** 0.5, 2) == 1.03 and "standard error of 1.03" in TEX
