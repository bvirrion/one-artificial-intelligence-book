"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("The model's variables average 2.34 and spread 3.64 about it", "s01_chaos",
     "climate over 20 runs of 20 units: mean 2.34, spread 3.64"),
    ("Fitted from days 10 to 40, the error doubles every 1.9 days", "s01_chaos",
     "error doubling time: 1.9 days"),
    ("stay within $10^{-4}$ for ten days", "s01_chaos", "day 10: the two runs differ by 9.1e-05"),
    ("Persistence starts well, 0.93 at six hours", "s02_baselines", "0.25 0.93 3.62"),
    ("3.28 against 3.63 at one day, 4.92 at two", "s02_baselines", "1.00 3.28 3.63 2.00 4.92 3.64"),
    ("0.34 at one day against persistence's 3.28", "s03_numerical", "1.00 0.34 3.28 3.63"),
    ("and at ten days, at 4.70", "s03_numerical", "10.00 4.70 5.07 3.63"),
    ("from one day on: 0.32 against 0.34, then 1.95 against 2.83 at five days", "s04_stepper",
     "1.00 0.32 0.34 3.28 2.00 0.60 0.69 4.92 3.00 0.96 1.22 5.46 5.00 1.95 2.83"),
    ("A network of 33\\,921 parameters, trained for three minutes on one core", "s04_stepper",
     "stepper: 33,921 parameters, 3 min on one core"),
    ("at five days its error is 1.95 against 2.83", "s04_stepper", "5.00 1.95 2.83 5.48"),
    ("Rollout training costs a little at six hours, 0.10 against 0.09", "s05_rollout",
     "0.25 0.09 0.10"),
    ("0.29 against 0.32 at one day, 1.66 against 1.95 at five, 3.64 against 3.91 at ten",
     "s05_rollout", "1.00 0.32 0.29"),
    ("a mean of 2.33 or 2.27 and a spread of 3.63 or 3.66", "s05_rollout",
     "four steps alone, days 50 to 100: mean 2.33, spread 3.63"),
    ("Persistence's skill is 0.18 at one day", "s06_skill", "1 0.18 0.99 0.99 0.99"),
    ("The numerical model keeps a skill of 0.38 at five days", "s06_skill",
     "5 -1.31 0.38 0.71 0.79"),
    ("the one-step stepper 0.71 at five and 0.38 at seven", "s06_skill",
     "7 -0.71 -0.16 0.38 0.49"),
    ("the rollout-trained stepper 0.79 at five, 0.49 at seven, and zero at ten", "s06_skill",
     "10 -0.96 -0.68 -0.16 -0.00"),
    ("memorises the run: training 0.025, test 0.123. On another run it is wrong by 1.025",
     "s07_split", "random steps: one-step error on training 0.025, test 0.123, another run 1.025"),
    ("Holding out the run's last fifth gives 1.028", "s07_split",
     "last fifth : one-step error on training 0.022, test 1.028, another run 1.062"),
    ("the steepest slope grows from 4.1 to 252.8 by $t = 0.75$", "s08_burgers",
     "t = 0.75: largest |u| 2.53, steepest slope 252.8"),
    ("then eases to 187.2", "s08_burgers", "t = 1.00: largest |u| 2.18, steepest slope 187.2"),
    ("halving the time step changes the answer by $10^{-5}$, doubling the grid by $9 \\times 10^{-3}$",
     "s08_burgers", "half the time step changes u by 1e-05, twice the points by 9e-03"),
    ("The operator has 106\\,977 real parameters", "s09_fno",
     "operator: 106,977 real parameters, 46 s on one core"),
    ("Its relative error is 0.041 at 64 points", "s09_fno",
     "64 points: relative error 0.041 256 points: relative error 0.041 1024 points: relative "
     "error 0.041"),
    ("gives 0.092, more than twice the error", "s09_fno",
     "1024 points, the 64-point answer interpolated: 0.092"),
    ("five times the error away from it, 0.051 against 0.010", "s10_front",
     "64 points: error near the front 0.051, away 0.010"),
    ("the operator's slope is 102 where the truth's is 161", "s10_front",
     "slope 161 true, 102 predicted (medians)"),
    ("0.29 against 0.32 at one day, 3.19 against 3.75 at ten", "s11_ensemble",
     "1 0.32 0.29 0.13"),
    ("0.13 against 0.29 at one day, and still 1.94 against 3.19 at ten", "s11_ensemble",
     "10 3.75 3.19 1.94"),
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


def test_figure_data_and_arithmetic():
    rmse = table("rmse.csv")
    assert len(rmse) == 30 and rmse[-1]["days"] == "15.0"
    assert [round(float(rmse[k]["learned4"]), 2) for k in (1, 9, 19)] == [0.29, 1.66, 3.64]
    assert all(abs(float(r["climatology"]) - 3.63) < 0.08 for r in rmse)
    ens = table("ensemble.csv")
    assert [round(float(ens[k]["spread"]), 2) for k in (1, 19)] == [0.13, 1.94]
    assert len(table("front_fine.csv")) == 1024 and len(table("front_coarse.csv")) == 64
    assert f"{2 ** 0.5 * 3.64:.2f}" == "5.15" and round(1.025 / 0.123, 1) == 8.3
    assert round(102 / 161, 2) == 0.63 and round(0.051 / 0.010) == 5
    assert round(697.7 / 170.9, 1) == 4.1
    assert all(s / e < 0.5 for s, e in ((0.13, 0.29), (0.21, 0.51), (0.33, 0.79), (0.73, 1.61),
                                        (1.19, 2.45)))
