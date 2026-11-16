"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from randomise import ranges  # noqa: E402

STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
SIM_ROBOT = "sim only sim 100% 100% 100% 100% 100% robot 8% 12% 13% 12% 8%"
RANDOMISED = "randomised sim 100% 59% 77% 100% 100% robot 90% 45% 95% 12% 62%"
CLAIMS = [
    ("In \\texttt{sim} the rod swings out to 213.8, 164.0, 154.8, 208.0, 187.6 and 145.8 degrees; in \\texttt{real}, under the same torques, to 202.7, 168.3, 173.4, 187.9, 184.1 and 171.1",
     "s01_pair", "sim : angle at 0.5, 1.0, ... 3.0 s: 213.8, 164.0, 154.8, 208.0, 187.6, 145.8 real: angle at 0.5, 1.0, ... 3.0 s: 202.7, 168.3, 173.4, 187.9, 184.1, 171.1"),
    ("In \\texttt{sim} the policy holds the rod upright in 100\\,\\% of the starts; on the robot, in 8\\,\\%", "s02_sim_policy",
     "sim : upright for the last 2.5 s in 100% of starts real: upright for the last 2.5 s in 8% of starts"),
    ("it holds the rod up in 8\\,\\% of them", "s02_sim_policy", "in 8% of starts"),
    ("Four more training seeds behave the same way: 100\\,\\% in \\texttt{sim} each, and 12, 13, 12 and 8\\,\\% on the robot", "s04_randomise", SIM_ROBOT),
    ("none does better than 13\\,\\%", "s04_randomise", SIM_ROBOT),
    ("The heavier rod alone leaves 45\\,\\% of the starts held; the damping alone, 99\\,\\%; the friction alone, 50\\,\\%; the delay and the noise alone, 100\\,\\% each; all five together, 8\\,\\%",
     "s03_factors", "mass 1.00 -> 1.15: 45% viscous 0.00 -> 0.26: 99% coulomb 0.00 -> 0.20: 50% delay 0.00 -> 0.02: 100% noise 0.00 -> 0.10: 100% all five at once: 8%"),
    ("The ranges: mass 0.90 to 1.40, damping and friction 0 to 0.30, delay 0 to 0.04\\,s, noise 0 to 0.20. Trained in \\texttt{sim} only, the five seeds hold the rod in 100\\,\\% of the starts in \\texttt{sim} and in 8, 12, 13, 12 and 8\\,\\% on the robot. Randomised, they hold it in 100, 59, 77, 100 and 100\\,\\% in \\texttt{sim}, and in 90, 45, 95, 12 and 62\\,\\% on the robot",
     "s04_randomise", "mass drawn from 0.90 to 1.40 viscous drawn from 0.00 to 0.30 coulomb drawn from 0.00 to 0.30 delay drawn from 0.00 to 0.04 noise drawn from 0.00 to 0.20 "
     + SIM_ROBOT + " " + RANDOMISED),
    ("for two seeds of five, 90 and 95\\,\\% on the robot, part of it for two more, 45 and 62\\,\\%, and none of it for seed~3, which is perfect in \\texttt{sim} and holds the robot's rod in 12\\,\\%",
     "s04_randomise", RANDOMISED),
    ("two seeds lose ground in \\texttt{sim} itself, 59 and 77\\,\\%", "s04_randomise", RANDOMISED),
    ("At width 0.5, with damping and friction up to 0.15, the three seeds hold the rod in 100\\,\\% of the starts in \\texttt{sim} and in 92, 75 and 97\\,\\% on the robot. At width 2.5, with damping and friction up to 0.75, in 100, 40 and 52\\,\\% in \\texttt{sim} and 25, 11 and 12\\,\\% on the robot",
     "s05_width", "width 0.5: damping up to 0.15, friction up to 0.15 sim 100% 100% 100% robot 92% 75% 97% "
     "width 2.5: damping up to 0.75, friction up to 0.75 sim 100% 40% 52% robot 25% 11% 12%"),
    ("every seed holds the robot's rod in 75\\,\\% of the starts or more", "s05_width", "robot 92% 75% 97%"),
    ("The fit is $\\ddot\\theta = 15.04 \\sin\\theta + 1.489\\,\\tau - 0.673\\,\\omega - 0.209 \\operatorname{sign}\\omega$, explaining 98.4\\,\\% of the variance of the acceleration. Identified: mass 2.02, damping 0.45, friction 0.14, no delay. A policy trained on that simulator holds the rod in 6\\,\\% of the starts there and 7\\,\\% on the robot",
     "s06_identify", "fit: accel = 15.04 sin(angle) + 1.489 torque - 0.673 speed - 0.209 sign(speed) the fit explains 98.4% of the variance of the acceleration "
     "identified: mass 2.02, viscous 0.45, coulomb 0.14, delay 0.00, noise 0.00 trained on the identified simulator: 6% on it, 7% on the robot"),
    ("Its rod weighs 2.02\\,kg, against 1.15", "s06_identify", "mass 2.02"),
    ("The fit is $\\ddot\\theta = 15.05 \\sin\\theta + 1.563\\,\\tau_k + 0.992\\,\\tau_{k-1} - 0.649\\,\\omega - 0.442 \\operatorname{sign}\\omega$, explaining 99.9\\,\\% of the variance. Identified: mass 1.174, damping 0.254, friction 0.173, delay 0.019\\,s. A policy trained on ranges of 20\\,\\% around these values holds the rod in 12\\,\\% of the starts on the identified simulator. The five randomised policies of \\cref{lst:vrs:sim-to-real:s04} hold it in 97, 70, 100, 12 and 75\\,\\% there, and in 90, 45, 95, 12 and 62\\,\\% on the robot",
     "s07_delay", "fit: accel = 15.05 sin(angle) + 1.563 torque + 0.992 torque before - 0.649 speed - 0.442 sign(speed) the fit explains 99.9% of the variance of the acceleration "
     "identified: mass 1.174, viscous 0.254, coulomb 0.173, delay 0.019, noise 0.000 trained near the identified simulator: 12% on it "
     "randomised, on the identified simulator: 97% 70% 100% 12% 75% randomised, on the robot: 90% 45% 95% 12% 62%"),
    ("97 against 90, 70 against 45, 100 against 95, 12 against 12 and 75 against 62\\,\\%", "s07_delay", "97% 70% 100% 12% 75% randomised, on the robot: 90% 45% 95% 12% 62%"),
    ("holds its own simulator's rod in 12\\,\\% of the starts", "s07_delay", "trained near the identified simulator: 12% on it"),
    ("Trained on \\texttt{sim} pictures, the locator is off by 0.5\\,cm on \\texttt{sim} pictures, 16.0\\,cm on \\texttt{random} ones and 9.4\\,cm on \\texttt{real} ones. Trained on \\texttt{random} pictures, by 1.2, 2.5 and 1.6\\,cm",
     "s09_pictures", "trained on sim : error sim 0.5 cm, random 16.0 cm, real 9.4 cm trained on random: error sim 1.2 cm, random 2.5 cm, real 1.6 cm"),
    ("9.4\\,cm on the robot's pictures", "s09_pictures", "real 9.4 cm"),
    ("it finds it to 1.6\\,cm on a style it has never seen", "s09_pictures", "real 1.6 cm"),
    ("On the robot's test starts the five seeds hold 90, 45, 95, 12 and 62\\,\\%; the best is seed~2. Reported at 95\\,\\%, it holds 95\\,\\% on fresh starts too; the five hold 59\\,\\% on fresh starts on average. Chosen on the identified simulator, the pick is seed~2 again, 95\\,\\% on fresh starts",
     "s10_leak", "on the robot's test starts: 90% 45% 95% 12% 62%; best 2 seed 2 reported at 95%; on fresh starts 95% the five on fresh starts: 59% on average "
     "picked on the identified simulator: seed 2, 95% on fresh ones"),
    ("in up to 95\\,\\% of the starts, 61\\,\\% on average over five seeds", "s04_randomise", RANDOMISED),
    ("Without memory, the three seeds hold the robot's rod in 90, 45 and 95\\,\\% of the starts and the second robot's in 63, 16 and 52\\,\\%. With a memory of 2, in 28, 82 and 78\\,\\%, and 6, 11 and 26\\,\\%. With a memory of 8, in 15, 66 and 97\\,\\%, and 7, 15 and 62\\,\\%",
     "s08_memory", "memory 0: robot 90% 45% 95% outside the ranges 63% 16% 52% memory 2: robot 28% 82% 78% outside the ranges 6% 11% 26% "
     "memory 8: robot 15% 66% 97% outside the ranges 7% 15% 62%"),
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
    factors = {r["factor"]: float(r["success"]) for r in table("factors.csv")}
    assert factors == {"mass": 0.45, "viscous": 0.99, "coulomb": 0.5, "delay": 1.0, "noise": 1.0, "all": 0.08}
    methods = table("methods.csv")
    assert [float(r["real"]) for r in methods if r["method"] == "0"] == [0.08, 0.12, 0.13, 0.12, 0.08]
    assert [float(r["real"]) for r in methods if r["method"] == "1"] == [0.9, 0.45, 0.95, 0.12, 0.62]
    assert [float(r["sim"]) for r in methods if r["method"] == "1"] == [1.0, 0.59, 0.77, 1.0, 1.0]
    means = {float(r["width"]): (float(r["sim"]), float(r["real"])) for r in table("width_mean.csv")}
    assert [round(100 * means[w][1]) for w in (0, 0.25, 0.5, 0.75, 1, 1.5, 2.5)] == [11, 37, 88, 92, 61, 50, 16]
    assert [means[w][0] for w in (0, 0.25, 0.5)] == [1.0, 1.0, 1.0] and round(100 * means[2.5][0]) == 64
    assert len(table("width.csv")) == 5 + 3 + 3 + 3 + 5 + 3 + 3
    for text in ("The heavier rod holds 45\\,\\% of the starts, the damping 99\\,\\%, the friction 50\\,\\%, the delay and the noise 100\\,\\%, all five 8\\,\\%",
                 "Trained in \\texttt{sim}: 100\\,\\% in \\texttt{sim} for every seed, 8 to 13\\,\\% on the robot. Randomised: 59 to 100\\,\\% in \\texttt{sim}, and 12, 45, 62, 90 and 95\\,\\% on the robot",
                 "On the robot the mean rises from 11\\,\\% at width 0 to 37\\,\\% at 0.25, 88\\,\\% at 0.5 and 92\\,\\% at 0.75, then falls to 61\\,\\% at 1, 50\\,\\% at 1.5 and 16\\,\\% at 2.5; in \\texttt{sim} it stays at 100\\,\\% up to width 0.5 and falls to 64\\,\\% at 2.5",
                 "peaks at widths 0.5 and 0.75, 88 and 92\\,\\% on average", "do better still, 88 to 92\\,\\%", "On average, 61\\,\\% on the robot against 11\\,\\% without randomisation",
                 "88\\,\\% on average"):
        assert text in TEX, text


def test_derived_numbers():
    assert round(213.8 - 202.7, 1) == 11.1 and round(180 - 171.1) == 9 and round(180 - 145.8) == 34
    assert 24_000 / 200 == 120 and round(math.degrees(0.2)) == 11 and 100 - 8 == 92
    assert ranges(1)["mass"] == (0.9, 1.4) and ranges(0.75)["viscous"][1] == pytest.approx(0.225)
    assert ranges(0.5)["viscous"][1] == 0.15 and ranges(2.5)["viscous"][1] == 0.75
    assert round(2 / 0.75, 1) == 2.7 and round(math.sqrt(60), 2) == 7.75 and round(2 / 0.75 / math.sqrt(60), 2) == 0.34
    assert round(3 / 2.555, 2) == 1.17 and round(0.992 / 2.555, 2) == 0.39 and round(0.992 / 2.555 * 50) == 19
    assert 1.563 + 0.992 == pytest.approx(2.555)
    assert all(abs(got - want) / want < 0.15 for got, want in ((1.174, 1.15), (0.254, 0.26), (0.173, 0.2), (0.019, 0.02)))
    assert round(1.2 - 0.5, 1) == 0.7 and 0.3 / 2 == 0.15
    assert round(sum((92, 75, 97)) / 3) == 88 and round(sum((90, 45, 95, 12, 62)) / 5) == 61
    assert [round(sum(x) / 3) for x in ((28, 82, 78), (15, 66, 97), (90, 45, 95))] == [63, 59, 77]
    assert [round(sum(x) / 3) for x in ((6, 11, 26), (7, 15, 62), (63, 16, 52))] == [14, 28, 44]
    assert 3 + 4 * 2 == 11 and 3 + 4 * 8 == 35
    for text in ("after 3\\,s it is 9 degrees from the bottom where the \\texttt{sim} rod is 34", "120 episodes of 10\\,s", "within 0.2\\,rad, 11 degrees",
                 "Together they cost 92 of 100", "15.04 against $1.5 \\times 10 = 15$", "at 2.7\\,rad/s, a third of the speed",
                 "gives a mass of $3 / 2.555 = 1.17$\\,kg, and the late share, $0.992 / 2.555 = 0.39$, a delay of 19\\,ms",
                 "Every parameter is now within 15\\,\\% of the robot's", "it gives up 0.7\\,cm", "would be off by 15\\,cm on average",
                 "At width 0.75 the damping is drawn up to 0.225, below the robot's 0.26",
                 "average 63 and 59\\,\\% against 77\\,\\% without", "14 and 28\\,\\% against 44\\,\\%", "which of its 11 or 35 inputs"):
        assert text in TEX, text
