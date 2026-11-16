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
    ("the best sine explains 12\\,\\% of its variance", "s02_in_order",
     "period 3.17 readings ( 9.50 days at the mean gap): explains 12%"),
    ("a sine of 3.702 days explains 85\\,\\%, and one of 0.787 days explains 81\\,\\%",
     "s04_lomb_scargle", "period 0.787 days (frequency 1.2703): explains 81%"),
    ("a sine of 3.702 days explains 85", "s04_lomb_scargle",
     "period 3.702 days (frequency 0.2701): explains 85%"),
    ("range from one night to 17.91 days, with a median of 2.01 and a mean of 3.00", "s01_star",
     "gaps: median 2.01 days, mean 3.00, longest 17.91"),
    ("a mean of 0.10 of a day with a spread of 0.04", "s01_star",
     "time of night (fraction of a day): mean 0.10, spread 0.04"),
    ("The best sine has a period of 3.17 readings, 9.50 days at the mean gap", "s02_in_order",
     "period 3.17 readings ( 9.50 days at the mean gap)"),
    ("the next two explain 9\\,\\% each", "s02_in_order",
     "period 2.13 readings ( 6.39 days at the mean gap): explains 9%"),
    ("The window is 0.94 at one cycle per day, 0.77 at two and 0.56 at three", "s03_window",
     "frequency 3.0003 per day (period 0.333 days): window 0.56"),
    ("The next peak, 0.08", "s03_window", "window 0.08"),
    ("1.370 days, at $|0.2703 - 1| = 0.7297$, 80\\,\\%", "s04_lomb_scargle",
     "period 1.370 days (frequency 0.7300): explains 80%"),
    ("The best period is 3.7005 days, with the likelihood within 2 of its maximum from 3.6997 to "
     "3.7014", "s05_gp", "best period 3.7005 days, interval 3.6997 to 3.7014"),
    ("by 79.9 and 96.1 in log likelihood", "s05_gp",
     "near 1.37: best log likelihood -96.1 against the best period"),
    ("by 79.9", "s05_gp", "near 0.787: best log likelihood -79.9"),
    ("The sensor misses 26\\,\\% of hours, 68\\,\\% of those above 22 and none below 18",
     "s06_missing", "missing: 26% of hours; 68% of hours above 22, 0% below 18"),
    ("The observed readings average 19.27 against a true mean of 20.33, and they put 12.9\\,\\% "
     "of hours above 22 where the truth is 30.0\\,\\%", "s06_missing",
     "observed only: mean 19.27, spread 2.54, share above 22 12.9%"),
    ("the spread shrinks from 2.96 to 2.19, and the share above 22 falls to 9.6\\,\\%",
     "s06_missing", "mean-imputed : mean 19.27, spread 2.19, share above 22 9.6%"),
    ("the truth is 30.0", "s06_missing", "true : mean 20.33, spread 2.96, share above 22 30.0%"),
    ("Positive series lose 36\\,\\% of their hours, the others 19\\,\\%", "s07_indicator",
     "label 1: 24% of series; missing 36% of hours there, 19% elsewhere"),
    ("reaches a test AUC of 0.944; with the indicator and the time since the last reading, 0.980",
     "s07_indicator", "with indicator : test AUC 0.980"),
    ("a test AUC of 0.944", "s07_indicator", "mean-imputed : test AUC 0.944"),
    ("reaches 0.938", "s07_indicator", "indicator alone: test AUC 0.938"),
    ("a loss of 0.0007 and an error of 0.019 at the observations", "s08_neural_ode",
     "1.0 0.0007 0.019 0.079 0.084"),
    ("larger than the largest gap of 2.13", "s08_neural_ode",
     "largest gap between observations 2.13"),
    ("still nearly as good, 0.023", "s08_neural_ode", "3.0 0.0009 0.023 0.245 0.290"),
    ("the step-3 model errs by 0.245, three times the step-0.1 model's 0.076; integrated finely, "
     "as the field would be if it were the true rate of change, by 0.290", "s08_neural_ode",
     "0.1 0.0007 0.019 0.076 0.076"),
    ("The GRU fits its training pairs to a loss of 0.00015", "s09_gru_time",
     "GRU with gaps: loss 0.00015; error from 15 to 30 0.154"),
    ("it errs by 0.154, twice the neural ODE's 0.075", "s09_gru_time",
     "neural ODE : error from 15 to 30 0.075"),
    ("errs by 0.241 from 5 to 30; at time 30 its energy is 0.055, more than twice the true 0.025",
     "s10_physics", "weight 0.0: loss 0.0003, error from 5 to 30 0.241, energy at 30 0.055"),
    ("the true 0.025", "s10_physics", "true energy at 30: 0.025"),
    ("0.0005, the error falls to 0.169 and the energy at 30 is 0.030", "s10_physics",
     "weight 1.0: loss 0.0005, error from 5 to 30 0.169, energy at 30 0.030"),
    ("losses of 0.0003 and 0.0004", "s11_conservation", "flux: loss 0.0004"),
    ("keeps the mass to within 0.003", "s11_conservation",
     "field: loss 0.0003; mass made by t=50: +0.003 +0.003 -0.497 +0.503 -0.697"),
    ("0.207 at worst against 0.498", "s11_conservation",
     "distance from the truth: 0.003 0.003 0.355 0.357 0.498"),
    ("0.207 at worst", "s11_conservation", "distance from the truth: 0.001 0.001 0.146 0.130 0.207"),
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
    mass = {float(r["t"]): r for r in table("mass.csv")}
    assert float(mass[0.0]["field"]) == 3.2 and abs(float(mass[10.0]["field"]) - 2.50) < 0.01
    assert all(abs(float(r["flux"]) - 3.2) < 1e-3 for r in mass.values())
    assert 0.2 < 1 - float(mass[10.0]["field"]) / 3.2 < 0.23
    period = table("periodogram.csv")
    best = max(period, key=lambda r: float(r["data"]))
    assert abs(float(best["f"]) - 0.27) < 0.002
    assert max(period, key=lambda r: float(r["window"]))["f"].startswith("1.0")
    ode = {float(r["t"]): r for r in table("ode.csv")}
    assert abs(float(ode[30.0]["ode"])) > abs(float(ode[30.0]["truth"])) * 5
    assert abs(float(ode[27.0]["gru"])) < 0.01
    assert len(table("folded.csv")) == 80 and len(table("ode_obs.csv")) == 30
    assert round(1 / 3.7 + 1, 4) == 1.2703 and round(1 - 1 / 3.7, 4) == 0.7297
    assert round((297.12 - 60.13) / 3.7) == 64 and "the 64 cycles of the season" in TEX
