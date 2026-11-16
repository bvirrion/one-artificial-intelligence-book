"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: they refit models or read the cached ones."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/25-deep-forecasting.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 1
    assert round((1 - 0.9) * (10 - 6), 1) == 0.4 and round(0.9 * (14 - 10), 1) == 3.6
    # exercise 2
    assert 3 / (3 + 1) == 0.75 and round(3 / 3.1, 2) == 0.97
    # exercise 3
    assert 60 * 1500 * 5 == 450_000 and 1500 * 5 == 7500
    assert 7500 * 3 == 22_500 and 7500 * 9 == 67_500
    assert 300 * 31 == 9300 and 300 * 30 == 9000
    # exercise 5: day 0 is a Wednesday, weekday 0 is a Monday
    assert (646 + 2) % 7 == 4 and (647 + 2) % 7 == 5 and (654 + 2) % 7 == 5
    assert (650 + 2) % 7 == 1 and (651 + 2) % 7 == 2
    # exercise 8
    assert round(1 + 0.182, 2) == 1.18
    # the problem
    assert round(4 * 1.7347, 3) == 6.939
    assert round(2.5 / 3.5, 2) == 0.71 and round(4 / 5, 2) == 0.80
    assert round(100 * (6.975 / 6.939 - 1), 1) == 0.5
    assert round(100 * (7.101 / 6.939 - 1), 1) == 2.3
    assert round(100 * (8.856 / 6.939 - 1)) == 28


SCRIPTS = {
    "features.py": ["every feature MASE 0.835; on promotion days forecast / sold 0.95",
                    "without the lags and the 28-day mean MASE 0.828",
                    "without the calendar MASE 0.833; on promotion days forecast / sold 0.93",
                    "without the promotion MASE 0.845; on promotion days forecast / sold 0.64",
                    "without item and store MASE 0.868"],
    "horizon.py": ["Holt-Winters, each series 0.93 1.08 0.91 0.83 0.80 0.80",
                   "LightGBM + item and store 0.88 1.04 0.87 0.78 0.75 0.75",
                   "its 0.5 quantile 0.81 0.96", "0.71 0.77"],
    "calibration.py": ["level 0.5: overall 0.552; days 1, 7, 14: 0.562 0.561 0.544; tiers "
                       "0.750 0.503 0.472; slow series strictly below 0.716",
                       "level 0.75: overall 0.760", "tiers 0.834 0.744 0.726",
                       "level 0.9: overall 0.893; days 1, 7, 14: 0.896 0.896 0.886; tiers "
                       "0.900 0.894 0.885; slow series strictly below 0.869",
                       "level 0.95: overall 0.940; days 1, 7, 14: 0.944 0.943 0.930"],
    "censored.py": ["0.189 of series-days sold out, 0.150 of demand unseen",
                    "trained on demand MASE 0.835; forecast / demand 0.940",
                    "trained on capped sales MASE 0.831; forecast / demand 0.798"],
    "hierarchy.py": ["0.5 quantiles: store totals at or below it on 0.098 of store-days; "
                     "summed / sold 0.874",
                     "0.9 quantiles: store totals at or below it on 1.000 of store-days; "
                     "summed / sold 1.655",
                     "summed / sold 0.955, store totals at or below it on 0.342",
                     "-0.087 and +0.182"],
    "how_much_to_stock.py": [
        "0.5: 0.617 0.6: 0.689 0.7: 0.765 0.75: 0.802",
        "shortage $1, newsvendor ratio 0.50: 0.5 3.856 0.6 3.911",
        "cheapest 0.5", "0.75 6.939 0.8 6.975", "cheapest 0.75",
        "0.9 10.769 0.95 11.055; cheapest 0.9",
        "0.75 1.7347", "four times it at 0.75 is the cost at $3: 6.939"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("$(1 - 0.9) \\times 4 = 0.4$", "$0.9 \\times 4 = 3.6$", "= -\\tau + P(Y \\le q)$",
              "$c_u = 4 - 1 = 3$", "$3/(3 + 1) = 0.75$", "$3/3.1 = 0.97$",
              "450\\,000 fits", "22\\,500 chosen parameters and 67\\,500 states",
              "9\\,300 leaf values and 9\\,000 thresholds", "MASE 0.835", "0.868",
              "0.845", "from 0.95 of what was sold to 0.64", "0.833, and promotion days 0.93",
              "0.828, slightly better", "9.06 units a series-day against 6.24",
              "0.81 on day 1 and 0.77 on day 14", "0.893 overall, 0.896, 0.896 and 0.886",
              "0.900, 0.894 and 0.885", "0.940, and slips to 0.930", "holds 0.760",
              "0.834 on the slow series", "0.552 overall and 0.750", "0.716 at the median "
              "and 0.869 at the 0.9", "18.9\\,\\%", "15.0\\,\\%", "0.831", "0.798", "0.940",
              "9.8\\,\\%", "0.874", "1.655", "0.955", "34\\,\\%", "$+0.182$", "1.18 times",
              "$4 \\times 1.7347 = 6.939$", "\\$3.856 against \\$3.911",
              "\\$6.939 against \\$6.975", "\\$10.769 against \\$11.055",
              "0.552 becomes 0.617", "cover 0.765 of series-days, and the 0.75's 0.802",
              "0.5\\,\\% more", "2.3\\,\\% more", "0.71 or 0.80", "28\\,\\% more",
              "from 0.94 to 0.80"):
        assert s in SOL, s
