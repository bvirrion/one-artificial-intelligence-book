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
    ("At every gain the mass peaks at 2.000\\,m, an overshoot of 100\\,\\%", "s01_proportional",
     "kp 16.0 N/m: peak 2.000 m, overshoot 100 %"),
    ("With $k_d = 2$ the mass overshoots by 44.4\\,\\% and settles in 3.53\\,s", "s02_derivative",
     "kd 2.0 N s/m: overshoot 44.4 %, settles in 3.53 s"),
    ("with 8, it does not overshoot and settles in 1.46\\,s", "s02_derivative", "kd 8.0 N s/m: overshoot 0.0 %, settles in 1.46 s"),
    ("crawls in over 4.74\\,s", "s02_derivative", "kd 20.0 N s/m: overshoot 0.0 %, settles in 4.74 s"),
    ("The slope pulls back with 0.855\\,N. PD alone stops 53.437\\,mm short", "s03_integral",
     "the slope pulls back with 0.855 N ki 0.0: overshoot 0.0 %, error after 20 s 53.437 mm"),
    ("at the price of overshoots of 7.9, 17.2 and 31.4\\,\\%", "s03_integral",
     "ki 5.0: overshoot 7.9 %, error after 20 s -0.096 mm ki 10.0: overshoot 17.2 %, error after 20 s 0.000 mm "
     "ki 20.0: overshoot 31.4 %"),
    ("0.096\\,mm past the setpoint", "s03_integral", "error after 20 s -0.096 mm"),
    ("Plain, the mass peaks at 2.007\\,m, 100.7\\,\\% past a 1\\,m step, and settles only after 16.00\\,s; its integral term reached 24.76\\,N",
     "s04_windup", "plain: peak 2.007 m, overshoot 100.7 %, settles in 16.00 s, integral up to 24.76 N"),
    ("Clamped, it peaks at 1.017\\,m and settles in 4.07\\,s, with an integral of at most 1.19\\,N", "s04_windup",
     "clamped: peak 1.017 m, overshoot 1.7 %, settles in 4.07 s, integral up to 1.19 N"),
    ("$A$ has eigenvalues 0.8242 and 1.2133, growth rates of $\\mp 3.867$ per second", "s05_linearise",
     "eigenvalues of A: [0.8242 1.2133], rates [-3.867 3.867] per second"),
    ("A tilt of 1 degree grows to 1.61, 3.85, 9.98 and 26.10 degrees in a second; the linear model says 26.21", "s05_linearise",
     "1.00 s: angle 26.10 deg, linear model 26.21 deg"),
    ("1.61, 3.85, 9.98", "s05_linearise", "0.50 s: angle 3.85 deg"),
    ("9.98 and 26.10", "s05_linearise", "0.75 s: angle 9.98 deg"),
    ("gravity adds 0.75\\,rad/s of speed per radian of tilt per step", "s05_linearise", "A = [[1.0375, 0.05], [0.75, 1.0]], B = [0.0075, 0.15]"),
    ("rank 2 of 2, though its smallest singular value is only 0.0052", "s06_controllability",
     "pendulum: rank 2 of 2, smallest singular value 0.0052"),
    ("One force on both carts gives rank 2 of 4; a force on each, 4 of 4", "s06_controllability",
     "one force on both carts: rank 2 of 4 a force on each cart: rank 4 of 4"),
    ("The iteration converges in 72 steps to $K = (19.693, 5.263)$. The closed loop's eigenvalues are 0.8537 and 0.2467",
     "s07_lqr", "converged in 72 steps; K = [19.693, 5.263] closed-loop eigenvalues [0.8537 0.2467]"),
    ("From 10 degrees the pendulum is at 5.4 degrees after 0.25\\,s, 0.5 after 1\\,s, 0.02 after 2\\,s", "s07_lqr",
     "0.25 s: angle 5.399 deg"),
    ("0.5 after 1\\,s", "s07_lqr", "1.00 s: angle 0.504 deg"),
    ("0.02 after 2\\,s", "s07_lqr", "2.00 s: angle 0.021 deg"),
    ("The gain asks for 3.44\\,N\\,m at the start; the motor gives 2", "s07_lqr", "largest torque asked 3.44 N m (the motor gives 2)"),
    ("With gravity flipped, the gain changes a little, to $(18.83, 5.33)$, and still holds, its eigenvalue 0.8650 on the pendulum",
     "s08_wrong_sign", "gravity flipped: K = [18.83, 5.33] largest |eigenvalue| 0.8402 on its model, 0.8650 on the pendulum from 5 deg: held"),
    ("With the motor flipped, the gain is $(-19.69, -5.26)$, perfect on its own model (0.8537), with an eigenvalue of 2.1374 on the pendulum, which is past horizontal after 0.55\\,s",
     "s08_wrong_sign", "motor flipped: K = [-19.69, -5.26] largest |eigenvalue| 0.8537 on its model, 2.1374 on the pendulum "
     "from 5 deg: past horizontal after 0.55 s"),
    ("LQR alone holds from 20 degrees, never further than 19.88 from the top; from 60 it falls and swings round to 179.41",
     "s09_swing_up", "LQR alone from 20 deg: furthest 19.88 deg from the top in 10 s LQR alone from 60 deg: furthest 179.41 deg"),
    ("reaches the top region after 3.15\\,s, and LQR then keeps the pendulum within 15.31 degrees", "s09_swing_up",
     "swing-up from 180 deg: LQR takes over at 3.15 s, then furthest 15.31 deg"),
    ("The gain is $(-8.59, -10.77, -71.74, -17.36)$. LQR holds 92 of the 100 starts, with a mean cost of 20.5 and a mean sum of squared force of 239\\,N$^2$",
     "s10_cartpole", "K = [-8.59, -10.77, -71.74, -17.36] LQR: 92 of 100 starts held for 500 steps; over those, mean cost 20.5, "
     "mean sum of squared force 239 N^2"),
    ("PPO holds all 100, with a cost of 188.6 and 50\\,000\\,N$^2$", "s10_cartpole",
     "PPO: 100 of 100 starts held for 500 steps; over those, mean cost 188.6, mean sum of squared force 50,000 N^2"),
    ("With the 10\\,N limit, 48.2\\,\\% of the grid is caught, from rest up to 29 degrees. With no limit, 80.4\\,\\%, from rest up to 49 degrees",
     "s11_saturation", "force limit 10.0 N: 48.2% of the grid caught; at rest, up to 29 deg force limit inf N: 80.4% of the grid caught; "
     "at rest, up to 49 deg"),
    ("$R = 0.01$ holds 92 starts and asks for up to 21.6\\,N; $R = 0.1$ holds all 100 and asks for 11.3\\,N; $R = 1$ holds all 100 and asks for 7.7\\,N",
     "s12_weights", "R = 0.01: holds 92 of 100; largest force asked 21.6 N"),
    ("$R = 0.1$ holds all 100 and asks for 11.3\\,N", "s12_weights", "R = 0.10: holds 100 of 100; largest force asked 11.3 N"),
    ("$R = 1$ holds all 100 and asks for 7.7\\,N", "s12_weights", "R = 1.00: holds 100 of 100; largest force asked 7.7 N"),
    ("the cost rises from 20.5 to 24.8 and 39.4 and the effort falls from 239 to 110 and 64\\,N$^2$", "s12_weights",
     "on the 92 starts all three hold: cost 24.8, effort 110 N^2"),
    ("24.8 and 39.4", "s12_weights", "on the 92 starts all three hold: cost 39.4, effort 64 N^2"),
    ("With the true model, the hand stays within 0.1\\,mm of the line and ends 0.2\\,mm from $B$", "s13_computed_torque",
     "computed torque, true model: off the line by up to 0.1 mm, ends 0.2 mm from B"),
    ("With the 20\\,\\%-light model, it is 33.2\\,mm off the line at worst and ends 34.0\\,mm short", "s13_computed_torque",
     "computed torque, 20 % light: off the line by up to 33.2 mm, ends 34.0 mm from B"),
    ("PD with gravity compensation: 24.6 and 17.9\\,mm", "s13_computed_torque",
     "PD plus gravity, true model: off the line by up to 24.6 mm, ends 17.9 mm from B"),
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
    steps = table("steps.csv")
    near = lambda t: min(steps, key=lambda r: abs(float(r["t"]) - t))  # noqa: E731
    assert max(float(r["p"]) for r in steps) > 1.99 and round(1 - float(near(19.9)["slope_pd"]), 3) == 0.053
    assert max(float(r["windup"]) for r in steps) > 1.99 and max(float(r["clamped"]) for r in steps) < 1.02
    assert "PD stops 53\\,mm short" in TEX and "the plain PID winds up and sails to 2\\,m" in TEX
    versus = table("versus.csv")
    both = [r for r in versus if r["lqr_held"] == "1" and r["ppo_held"] == "1"]
    assert len(both) == 92 and all(float(r["lqr_cost"]) < float(r["ppo_cost"]) for r in both)
    lqr = [float(r["lqr_cost"]) for r in both]
    ppo = [float(r["ppo_cost"]) for r in both]
    assert (round(min(lqr), 2), round(max(lqr)), round(min(ppo)), round(max(ppo))) == (0.19, 80, 17, 999)
    assert "LQR's costs run from 0.19 to 80, PPO's from 17 to 999" in TEX
    lost = [abs(float(r["angle"])) for r in versus if r["lqr_held"] == "0"]
    assert len(lost) == 8 and sum(a < 0.6 for a in lost) == 2 and max(lost) > 7
    assert "include starts tilted by 7 degrees, but also two less than 0.6 degrees from upright" in TEX
    region = table("region.csv")
    rising = sum(int(r["limited"]) for r in region if float(r["speed"]) > 0)
    falling_back = sum(int(r["limited"]) for r in region if float(r["speed"]) < 0)
    assert rising < falling_back / 2
    assert "Starts with the pole falling further (positive speed) are lost first" in TEX


def test_derived_numbers():
    assert round(0.855 / 16 * 1000, 1) == 53.4 and round(1 - 0.855, 3) == 0.145
    assert round(24.76 / 1.0) == 25 and round(24.76 / 0.855) == 29
    assert round(1.5 * 10 * 0.05, 2) == 0.75 and round(1 + 0.05 * 0.75, 4) == 1.0375
    assert round(math.exp(3.867)) == 48 and round(1 - 0.8537, 2) == 0.15 and round(0.55 / 0.05) == 11
    assert round(188.6 / 20.5) == 9 and round(50000 / 239, -2) == 200 and 500 * 10**2 == 50000
    assert round(24.8 / 20.5 - 1, 1) == 0.2 and round(110 / 239, 1) == 0.5
    assert 1.0 * 10 * 0.5 == 5.0 and math.isclose(2 * math.sqrt(16 * 1), 8) and math.isclose(2 * math.sqrt(100), 20)
    for text in ("an error of $0.855 / 16$\\,m", "The motor's net push up the slope is 0.145\\,N",
                 "25 times what the motor can give and 29 times the slope's pull", "$1.5 \\times 10 \\times 0.05$",
                 "$e^{3.867}$ = 48 times a second", "a tilt shrinking by 15\\,\\% a step", "past horizontal in 11 steps",
                 "9 times lower on average", "$500 \\times 10^2 = 50\\,000$\\,N$^2$, 200 times LQR's effort",
                 "costs 20\\,\\% in motion, halves the effort", "(that takes 5)", "$k_d = 8 = 2\\sqrt{k_p m}$",
                 "from 11.4 to 21.6\\,N"):
        assert text in TEX, text
