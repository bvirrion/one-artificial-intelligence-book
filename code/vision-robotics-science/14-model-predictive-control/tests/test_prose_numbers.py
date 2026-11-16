"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("The gain is $(0.304, 0.785)$. After 0.8\\,s the cart is at $-1.028$\\,m, moving at 0.83\\,m/s", "s01_lqr_wall",
     "LQR gain K = [0.304, 0.785] step 8 (0.8 s): cart at -1.028 m, speed -0.83 m/s"),
    ("no further left than $-1.000$\\,m, the wall itself, with the motor at its full 2.00\\,N", "s02_mpc",
     "furthest left -1.000 m (wall at -1.0); largest force 2.00 N"),
    ("after 6\\,s it is 12.5\\,cm from the centre, coming back at 0.127\\,m/s", "s02_mpc",
     "after 6 s: position -0.125 m, speed +0.127 m/s"),
    ("the first gain equals LQR's $(0.3038, 0.7854)$ at every horizon, to $10^{-14}$", "s03_equals_lqr",
     "H = 20, terminal weight Riccati: first gain [0.3038, 0.7854], gap to LQR 1.0e-14"),
    ("it is $(0.0005, 0.001)$ at one step, $(0.0125, 0.0097)$ at 5 and $(0.1758, 0.2575)$ at 20", "s03_equals_lqr",
     "H = 20, terminal weight Q only: first gain [0.1758, 0.2575]"),
    ("$(0.0125, 0.0097)$ at 5", "s03_equals_lqr", "H = 5, terminal weight Q only: first gain [0.0125, 0.0097]"),
    ("$(0.0005, 0.001)$ at one step", "s03_equals_lqr", "H = 1, terminal weight Q only: first gain [0.0005, 0.001]"),
    ("With 2, 3 and 4 steps, the problem has no solution at step 6, 6 and 5", "s04_horizon",
     "H = 2: no solution at step 6, cart at -0.842 m, moving -1.04 m/s SLSQP: Positive directional derivative for linesearch "
     "H = 3: no solution at step 6, cart at -0.837 m, moving -0.96 m/s SLSQP: Positive directional derivative for linesearch "
     "H = 4: no solution at step 5, cart at -0.730 m, moving -1.10 m/s"),
    ("the cart 16 to 27\\,cm from the wall at 0.96 to 1.10\\,m/s", "s04_horizon", "cart at -0.730 m, moving -1.10 m/s"),
    ("by then the cart is 15.8\\,cm from it at 1.04\\,m/s", "s04_horizon", "cart at -0.842 m, moving -1.04 m/s"),
    ("``Positive directional derivative for linesearch''", "s04_horizon", "Positive directional derivative for linesearch"),
    ("From 5 steps on, every problem is solved and the cart stops at the wall", "s04_horizon",
     "H = 5: every step solved; furthest left -1.000 m"),
    ("The cart passes the wall by 39.2\\,cm with a weight of 100, by 9.1\\,cm with $10^4$, and by 6.5\\,cm with $10^6$", "s05_soft",
     "weight 100: 60 of 60 steps solved; furthest left -1.392 m, 39.2 cm past the wall weight 10,000: 60 of 60 steps solved; "
     "furthest left -1.091 m, 9.1 cm past the wall weight 1,000,000: 60 of 60 steps solved; furthest left -1.065 m, 6.5 cm"),
    ("Without the terminal constraint, 95 starts have a first plan and 15 of them fail later. With it, 38 starts have a first plan, and none fails later",
     "s06_terminal", "terminal constraint off: first problem solved for 95 starts; 15 of those fail later terminal constraint on : "
     "first problem solved for 38 starts; 0 of those fail later"),
    ("Shooting brings the cost from 987.0 to 567.1 in 50 iterations, then crawls: 552.0 at 100, 547.7 at 200, 542.0 at 400",
     "s07_shooting", "iteration 400: cost 542.0"),
    ("567.1 in 50", "s07_shooting", "iteration 50: cost 567.1"),
    ("552.0 at 100, 547.7 at 200", "s07_shooting", "iteration 100: cost 552.0; mean |gradient| 1.37 (first 10), 0.00 (last 10) "
     "shooting, iteration 200: cost 547.7"),
    ("stays between 0.28 and 6.82 on average", "s07_shooting", "iteration 10: cost 816.7; mean |gradient| 6.82 (first 10)"),
    ("between 0.28 and", "s07_shooting", "iteration 0: cost 987.0; mean |gradient| 0.28 (first 10)"),
    ("The cross-entropy method reaches 563.8 in 60 rounds", "s07_shooting", "CEM, 60 rounds of 200 plans: the mean plan costs 563.8"),
    ("iLQR goes from 987.0 to 755.6 in one iteration, lingers near 750 for ten, then drops to 469.6 and converges after 31 iterations, with the pendulum 13.5 degrees from the top at 5\\,s",
     "s08_ilqr", "converged: True, after 31 iterations; at 5 s the pendulum is 13.5 deg from the top"),
    ("755.6 in one iteration", "s08_ilqr", "iLQR, iteration 1: cost 755.6"),
    ("lingers near 750", "s08_ilqr", "iLQR, iteration 10: cost 749.1"),
    ("half the torques at the motor's limit", "s08_ilqr", "torques at the limit: 49% of the plan"),
    ("The straight line costs 337.8 but breaks the dynamics by up to 0.75. SLSQP reaches 314.5 in 10 iterations, 295.3 in 50, and stops after 95 with the defects at $4.2 \\times 10^{-12}$",
     "s09_collocation", "the straight line: cost 337.8, largest defect 0.75"),
    ("314.5 in 10 iterations, 295.3 in 50", "s09_collocation",
     "collocation, iteration 10: cost 314.5 collocation, iteration 20: cost 297.5 collocation, iteration 50: cost 295.3"),
    ("stops after 95 with the defects at $4.2 \\times 10^{-12}$", "s09_collocation",
     "Optimization terminated successfully after 95 iterations: cost 295.3, largest defect 4.2e-12"),
    ("Replayed in the simulator, the torques cost 295.3 and leave the pendulum upright at 5\\,s", "s09_collocation",
     "its torques replayed in the simulator: cost 295.3; at 5 s, 0.0 deg from the top"),
    ("Cold, the controller costs 777.2, needs 22.6 iterations per step on average, and never gets the pendulum up: in the last second it is up to 171.7 degrees from the top",
     "s10_warm_start", "cold: cost 777.2; iterations per step: mean 22.6, largest 100 in the last second, at most 171.7 deg"),
    ("Warm, it costs 295.4, needs 3.0 iterations per step on average, and holds the pendulum upright", "s10_warm_start",
     "warm: cost 295.4; iterations per step: mean 3.0, largest 100 in the last second, at most 0.0 deg"),
    ("With a cap of 1, 2 or 3 iterations, the controller costs 337.8, 322.5 and 314.5 and holds the pendulum upright, never late",
     "s11_time_budget", "cap 1: cost 337.8; longest overrun 0 periods; last second within 0.0 deg cap 2: cost 322.5; longest "
     "overrun 0 periods; last second within 0.0 deg cap 3: cost 314.5; longest overrun 0 periods"),
    ("With no cap, its first solve overruns by 33 periods, and the pendulum ends hanging down, cost 1\\,104.0", "s11_time_budget",
     "cap none: cost 1104.0; longest overrun 33 periods; last second within 180.0 deg"),
]


def output(step):
    return " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data():
    cart = table("cart.csv")
    assert len(cart) == 61 and min(float(r["hard"]) for r in cart) >= -1.0 - 1e-6
    assert round(min(float(r["lqr"]) for r in cart), 2) == -1.45 and round(-1 - min(float(r["soft"]) for r in cart), 3) == 0.091
    assert "would run 45\\,cm past it" in TEX and "passes it by 9.1\\,cm" in TEX
    swing = table("swingup.csv")
    last = {m: [float(r["cost"]) for r in swing if r["method"] == m][-1] for m in "0123"}
    assert [round(last[m], 1) for m in "0123"] == [542.0, 469.6, 295.3, 563.8]
    assert "Shooting (Adam, 400 iterations) stalls at 542.0, CEM (200 plans a round) at 563.8; iLQR converges to 469.6 after 31; collocation reaches 295.3" in TEX
    steps = table("iterations.csv")
    warm = [int(float(r["warm"])) for r in steps]
    cold = [int(float(r["cold"])) for r in steps]
    assert len(steps) == 120 and warm.count(1) == 99 and warm.count(2) == 18 and warm[:2] == [100, 100]
    assert sum(c >= 100 for c in cold) == 13 and round(sum(cold) / 120, 1) == 22.6 and round(sum(warm) / 120, 1) == 3.0
    assert "hit the cap on 13 steps of 120" in TEX and "one on 99 steps and two on 18" in TEX
    assert "Of the 120 steps, 99 need a single iteration and 18 need two" in TEX


def test_derived_numbers():
    assert round(1.8 * 0.2, 2) == 0.36 and round(1.04**2 / 4, 2) == 0.27 and round(1 - 0.842, 3) == 0.158
    assert 95 - 38 == 57 and 95 - 15 - 38 >= 42 - 0 and round(33 * 0.05, 2) == 1.65
    assert round(100 * (1 - 295.3 / 469.6)) == 37 and round(100 * (1 - 295.3 / 542.0)) == 46
    assert round(-1.028 + 1, 3) == -0.028
    for text in ("about 0.36\\,m at the start", "$1.04^2 / 4 = 27$\\,cm", "57 fewer starts than the plain controller, at least 42",
                 "only 15 of its 95 fail", "a state 1.65\\,s old", "37\\,\\% below iLQR's and 46\\,\\% below shooting's",
                 "Hanging still for 5\\,s costs 987"):
        assert text in TEX, text
    assert math.isclose(2.0 / 1.0, 2.0)
