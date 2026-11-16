"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import math
import re
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("The random configurations put the hand between 0.200 and 1.800\\,m from the base", "s01_forward",
     "20,000 random configurations: hand from 0.200 to 1.800 m of the base"),
    ("folded back, at $(0.20, 0)$", "s01_forward", "q = ( 0, 180) deg: hand at ( 0.20, 0.00) m"),
    ("to $4.4 \\times 10^{-16}$\\,m for two links and $7.6 \\times 10^{-16}$ for three", "s02_transforms",
     "2 links: largest difference from fk 4.4e-16 m"),
    ("$7.6 \\times 10^{-16}$ for three", "s02_transforms", "3 links: largest difference from fk 7.6e-16 m"),
    ("The joints turn by 89.4 and $-64.4$ degrees", "s03_arc", "joints move [ 89.4 -64.4] deg at constant speed"),
    ("it travels 1.62\\,m instead of 1.48, at speeds between 1.43 and 1.79\\,m/s", "s03_arc",
     "path length 1.62 m; hand speed from 1.43 to 1.79 m/s"),
    ("The hand leaves the line by up to 0.29\\,m", "s03_arc", "hand leaves the line by up to 0.29 m"),
    ("move its hand 1.48\\,m in a straight line", "s03_arc", "a line 1.48 m long"),
    ("agree to $3 \\times 10^{-11}$ or better", "s04_jacobian", "largest gap 3.0e-11"),
    ("the smallest singular value falls from 0.5726 to 0.0071; the condition number rises from 2.4 to 277.9", "s05_singular",
     "90 1.281 1.397 0.5726 2.4 0.8000"),
    ("from 0.5726 to 0.0071", "s05_singular", "1 1.800 1.970 0.0071 277.9 0.0140"),
    ("Newton's error grows once, from 0.55 to 0.64\\,m, then falls to $7.2 \\times 10^{-11}$ in four steps", "s06_newton",
     "Newton 0: error 5.5e-01 m Newton 1: error 6.4e-01 m Newton 2: error 8.6e-02 m Newton 3: error 4.6e-03 m "
     "Newton 4: error 1.1e-05 m Newton 5: error 7.2e-11 m"),
    ("the fastest joint turns at 33, 83, 266 and 827\\,deg/s at 50, 10, 1 and 0.1\\,cm from it", "s06_newton",
     "50.00 cm from the edge at t = 0.680 s: elbow 73.08 deg, joint speeds 33 deg/s"),
    ("266 and 827\\,deg/s", "s06_newton", "1.00 cm from the edge at t = 1.660 s: elbow 10.66 deg, joint speeds 266 deg/s"),
    ("827\\,deg/s at 50", "s06_newton", "0.10 cm from the edge at t = 1.678 s: elbow 3.44 deg, joint speeds 827 deg/s"),
    ("83, 266", "s06_newton", "10.00 cm from the edge at t = 1.480 s: elbow 33.57 deg, joint speeds 83 deg/s"),
    ("\\texttt{numpy} raises \\texttt{LinAlgError: Singular matrix}", "s06_newton", "at full stretch: LinAlgError: Singular matrix"),
    ("Undamped, the fastest joint reaches 632\\,590\\,deg/s", "s07_damped",
     "lambda 0.00: fastest joint 632,590 deg/s, lag 0.0 mm, ends 1.7 cm from the edge"),
    ("it reaches 1\\,072, 249 and 94\\,deg/s, and the hand lags the line by up to 0.1, 1.6 and 18.9\\,mm", "s07_damped",
     "lambda 0.05: fastest joint 249 deg/s, lag 1.6 mm, ends 0.2 cm from the edge"),
    ("1\\,072, 249 and 94", "s07_damped", "lambda 0.01: fastest joint 1,072 deg/s, lag 0.1 mm, ends 0.2 cm from the edge"),
    ("94\\,deg/s, and the hand", "s07_damped", "lambda 0.20: fastest joint 94 deg/s, lag 18.9 mm, ends 0.2 cm from the edge"),
    ("the wrist unfolds from 149 to 56.7 degrees and the elbow bends from 2.9 to 74.7, while the manipulability rises from 0.225 to 0.584",
     "s08_null_space", "t = 3.00 s: joints [-20.8 74.7 56.7] deg, manipulability 0.584, hand moved 0.000 mm"),
    ("from 149", "s08_null_space", "t = 0.00 s: joints [ 17.2 2.9 149. ] deg, manipulability 0.225, hand moved 0.000 mm"),
    ("Without the pull, it drifts by 0.1\\,mm", "s08_null_space", "without the pull, after 3 s the hand has moved 0.1 mm"),
    ("The shoulder's entry of $M$ falls from 1.944 to 0.664\\,kg\\,m$^2$", "s09_dynamics",
     "elbow 0 deg: M = [[1.944, 0.491], [0.491, 0.171]] kg m^2"),
    ("to 0.664", "s09_dynamics", "elbow 180 deg: M = [[0.664, -0.149], [-0.149, 0.171]] kg m^2"),
    ("Holding the arm stretched and level takes 15.89 and 3.14\\,N\\,m", "s09_dynamics",
     "holding q = ( 0, 0) deg takes (15.89, 3.14) N m"),
    ("puts $-1.28$\\,N\\,m on the shoulder", "s09_dynamics", "velocity torques (-1.28, 0.00) N m"),
    ("explicit Euler gains 0.027, 0.057, 0.085 and 0.115\\,J", "s10_integrators", "explicit: +0.027 +0.057 +0.085 +0.115"),
    ("semi-implicit Euler stays within 0.002\\,J", "s10_integrators", "semi-implicit: -0.002 +0.000 +0.002 +0.002"),
    ("explicit gains 1.610\\,J in 10\\,s, semi-implicit loses 2.926\\,J", "s10_integrators",
     "explicit: +0.411 +0.771 +1.237 +1.610 semi-implicit: -0.823 -1.908 -2.825 -2.926"),
    ("The swing holds 1.364\\,J", "s11_step_size", "the swing's energy: 1.364 J; 10 % of it: 0.136 J"),
    ("Explicit Euler strays by 33.8, 14.0, 2.56, 0.55 and 0.115\\,J at 50, 20, 10, 4 and 1\\,ms; semi-implicit by 0.150, 0.057, 0.028, 0.011 and 0.003\\,J",
     "s11_step_size", "50 ms +8.380 33.792 +0.099 0.150 20 ms +13.144 13.968 +0.040 0.057 10 ms +2.559 2.559 +0.020 0.028 "
     "4 ms +0.547 0.547 +0.008 0.011 1 ms +0.115 0.115 +0.002 0.003"),
    ("The largest usable step is 1\\,ms explicit and 20\\,ms semi-implicit", "s11_step_size",
     "largest usable step, explicit: 1 ms largest usable step, semi-implicit: 20 ms"),
    ("78.0\\,\\% of the joint configurations can be held", "s12_torque_limit", "holdable with 12 N m: 78.0% of joint configurations"),
    ("can be held at 45 degrees above level (11.24\\,N\\,m) but not at 40 (12.17\\,N\\,m); the limit is 41.0 degrees", "s12_torque_limit",
     "stretched at 45 deg above level: shoulder needs 11.24 N m: holds stretched at 40 deg above level: shoulder needs 12.17 N m: cannot hold"),
    ("the limit is 41.0", "s12_torque_limit", "lowest holdable when stretched: 41.0 deg above level"),
    ("by 2\\,s the shoulder is 99.5 degrees below level; at 6\\,s the joints still move at 0.20\\,rad/s", "s12_torque_limit",
     "holding where it is, 2.0 s: shoulder -99.5, elbow 15.7 deg; fastest joint 0.70 rad/s"),
    ("after 6\\,s the shoulder is at $-113$ degrees and still moving", "s12_torque_limit",
     "holding where it is, 6.0 s: shoulder -113.0, elbow -40.6 deg; fastest joint 0.20 rad/s"),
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
    arms = table("path_arms.csv")
    for row, text in zip(arms, ("(0,0) (0.8615,0.5077) (1.6,0.2)", "(0,0) (-0.4993,0.8664) (0.3,0.9)"), strict=True):
        assert f"(0,0) ({float(row['x1']):g},{float(row['y1']):g}) ({float(row['x2']):g},{float(row['y2']):g})" == text
        assert text in TEX, text
    path = table("path.csv")
    off = max(abs(float(r["x"]) - float(r["lx"])) + abs(float(r["y"]) - float(r["ly"])) for r in path)
    assert off > 0.29
    ws = table("workspace.csv")
    best = max(ws, key=lambda r: float(r["smin"]))
    assert best["smin"] == "0.7071" and round(math.hypot(float(best["x"]), float(best["y"])), 1) == 0.8
    assert "It is largest, 0.71, about 0.8\\,m from the base" in TEX
    energy = {(r["k"], r["t"]): float(r["change"]) for r in table("energy.csv")}
    assert round(energy[("2", "10.00")], 2) == 2.56 and round(energy[("0", "10.00")], 2) == 0.12
    semi10 = max(abs(v) for (k, _), v in energy.items() if k == "3")
    semi1 = max(abs(v) for (k, _), v in energy.items() if k == "1")
    assert semi10 < 0.03 and semi1 < 0.003
    assert "Explicit Euler (red) gains 2.56\\,J at 10\\,ms steps and 0.12\\,J at 1\\,ms; semi-implicit Euler (blue) stays within 0.03\\,J at 10\\,ms and 0.003\\,J at 1\\,ms" in TEX


def test_derived_numbers():
    assert round(9.81 * (1.0 * 0.5 + 0.8 * 1.4), 2) == 15.89 and round(15.89 - 12, 2) == 3.89
    assert round(0.8 * 1.0 * 0.4 * math.sin(math.pi / 2) * 4, 2) == 1.28
    r = math.sqrt(1 + 0.64 + 1.6 * math.cos(math.radians(1)))
    assert round((1.8 - r) * 1000, 2) == 0.07
    assert round(1.944 / 0.664, 1) == 2.9 and round((1.62 - 1.48) / 1.48, 2) == 0.09
    assert round(0.115 / 10, 4) == 0.0115 and round(33.792 / 1.364) == 25 and round(2.559 / 0.115) == 22
    assert round(2.559 / 0.028) == 91 and round(149 - 56.7) == 92 and round(math.sqrt(10), 2) == 3.16
    assert round(266 / 83, 1) == 3.2 and round(827 / 266, 1) == 3.1
    sigma = np.sqrt(1.8**2 + 0.8**2)
    assert round(sigma, 3) == 1.970
    for text in ("15.89\\,N\\,m at the shoulder holds the level arm", "$9.81 \\times (1.0 \\times 0.5 + 0.8 \\times 1.4)$",
                 "the clipped shoulder is short by 3.89\\,N\\,m", "$-m_2 l_1 \\frac{l_2}{2} \\sin q_2\\, \\dot q_2^2 = -1.28$\\,N\\,m",
                 "only 0.07\\,mm inside the edge", "0.0115\\,J a second", "is 25 times the energy", "shrinks 22-fold",
                 "91 times larger at 10\\,ms", "its wrist opening by 92 degrees", "about 3.2, the square root of ten"):
        assert text in TEX, text
