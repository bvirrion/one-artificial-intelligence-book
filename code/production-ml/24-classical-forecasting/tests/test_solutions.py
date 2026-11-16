"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: they rerun the backtests."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/24-classical-forecasting.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 1: day 0 is a Wednesday, so day 689 is a Saturday
    assert 689 == 7 * 98 + 3 and (689 + 2) % 7 == 5 and (690 + 2) % 7 == 6
    assert 690 + 7 - 1 - 7 == 689 and 690 + 14 - 1 - 14 == 689
    assert round(204.4 / 75.5, 2) == 2.71
    # exercise 2
    assert round(0.88**7, 3) == 0.409 and round(1 - 0.88**7, 3) == 0.591
    assert round(math.log(0.5) / math.log(0.88), 1) == 5.4
    # exercise 3
    assert round(83.9 / 1.332, 1) == 63.0
    # exercise 4
    assert round(0.236 / 0.019) == 12
    # exercise 5
    assert round(1 / 1.236, 2) == 0.81 and round(3.016 - 2.330, 2) == 0.69
    assert round(1.200 - 1.137, 2) == 0.06 and 723 - 364 == 359 and 724 - 364 == 360
    # exercise 6
    assert round(0.88 - 0.58, 2) == 0.30
    # exercise 7
    assert round(1.53 - 1.00, 2) == 0.53 and len(range(548, 717)) == 169
    assert divmod(29, 7) == (4, 1)
    # the problem
    assert round(1.22 - 0.97, 2) == 0.25 and round(1.22 - 0.89, 2) == 0.33
    assert round(100 * math.log(1.236) / 365, 2) == 0.06 and round(1 / 0.05) == 20
    assert len(range(366, 730 - 91 + 1, 6)) == 46


SCRIPTS = {
    "origins.py": ["Holt-Winters wins at 29 of 29 origins; MASE gain from +0.114 to +0.305, "
                   "mean +0.224", "first 1 origins: mean gain +0.152",
                   "first 3 origins: mean gain +0.170", "first 5 origins: mean gain +0.203",
                   "first 10 origins: mean gain +0.215", "with all 29: +0.224 +- 0.019"],
    "last_year.py": ["last week MASE 1.332; at the year-end origins 3.016, at the others 1.137",
                     "last year MASE 2.380; at the year-end origins 3.763, at the others 2.221",
                     "last year, grown MASE 1.317; at the year-end origins 2.330, at the "
                     "others 1.200"],
    "mape_bias.py": ["c 0.6: MAPE on sales days 52.7 %, MASE 0.921, total forecast / total "
                     "sold 0.58", "c 0.8: MAPE on sales days 56.4 %, MASE 0.863",
                     "c 0.9: MAPE on sales days 61.0 %, MASE 0.862, total forecast / total "
                     "sold 0.88", "c 0.5: MAPE on sales days 54.4 %, MASE 0.980",
                     "c 0.7: MAPE on sales days 53.5 %, MASE 0.882"],
    "spacing.py": ["origins every 7 days (25)",
                   "1.29 1.53 1.27 1.23 1.00 1.19 1.23",
                   "horizons on a single weekday: 14 of 14; days 1-7 range 0.52",
                   "origins every 6 days (29)",
                   "horizons on a single weekday: 0 of 14; days 1-7 range 0.15"],
    "intervals.py": ["by horizon 1/7/14: [-0.130, +0.135], [-0.131, +0.151], [-0.132, +0.174]",
                     "coverage on origins 15-29: 0.731; at the year-end origins 0.413"],
    "beat_the_calendar.py": [
        "Holt-Winters +0.25 +0.25 +0.25 +0.25 +0.26 +0.27 +0.15 +0.20 +0.22 +0.19 +0.23 "
        "+0.20 +0.20 +0.23 0.06 0.05 0.07 0.05 0.06 0.06 0.13 0.08 0.07 0.06 0.07 0.07 "
        "0.06 0.12 week 1 +0.239 +- 0.020; week 2 +0.209 +- 0.026",
        "gradient boosting +0.33 +0.33 +0.32 +0.37 +0.33 +0.41 +0.28 +0.29 +0.31 +0.27 "
        "+0.34 +0.36 +0.38 +0.35 0.08 0.06 0.14 0.13 0.11 0.16 0.07 0.07 0.09 0.10 0.12 "
        "0.12 0.13 0.16 week 1 +0.337 +- 0.070; week 2 +0.328 +- 0.072",
        "Part II: Holt-Winters, 46 origins from day 366, gain by week ahead week 1: "
        "+0.238 +- 0.038 week 2: +0.175 +- 0.025 week 3: +0.152 +- 0.025 week 4: +0.104 "
        "+- 0.047 week 5: +0.057 +- 0.064 week 6: +0.027 +- 0.086 week 7: -0.051 +- 0.112",
        "week 13: -0.286 +- 0.258 Part III",
        "without its trend, 46 origins from day 366, gain by week ahead week 1: +0.253 +- "
        "0.046", "week 13: +0.193 +- 0.035"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("$689 = 7 \\times 98 + 3$", "$204.4/75.5 = 2.71$",
              "$1 - 0.88^7 = 1 - 0.409 = 0.591$", "$j = \\ln 0.5/\\ln 0.88 = 5.4$",
              "$83.9/1.332 = 63.0$", "by $+0.114$ to $+0.305$ in MASE, $+0.224$ on average",
              "first origin alone is $+0.152$, from the first 3 $+0.170$, from 5 $+0.203$, "
              "from 10 $+0.215$, and from all 29 $+0.224 \\pm 0.019$",
              "Last week scores 1.332, 3.016 at the year-end origins and 1.137 at the others; "
              "last year 2.380, 3.763 and 2.221; last year grown 1.317, 2.330 and 1.200",
              "by 0.69", "by 0.06", "$c = 0.6$, 52.7\\,\\%", "$c = 0.9$, 0.862 (0.863 at 0.8)",
              "0.58 of demand in total, MASE's 0.88", "range over 0.52 in MASE (from 1.00 to "
              "1.53)", "first week's range is 0.15", "$[-13.1\\,\\%, +15.1\\,\\%]$ at 7",
              "$[-13.2\\,\\%, +17.4\\,\\%]$ at 14", "cover 0.731", "year-end origins 0.413",
              "$1.22 - 0.97 = 0.25$", "$1.22 - 0.89 = 0.33$", "$+0.15 \\pm 0.13$",
              "$+0.23 \\pm 0.12$", "from $+0.27$ to $+0.41$, with half-widths of 0.06 to 0.16",
              "$+0.239 \\pm 0.020$ in the first and $+0.209 \\pm 0.026$",
              "$+0.337 \\pm 0.070$ and $+0.328 \\pm 0.072$", "$+0.238 \\pm 0.038$",
              "$+0.104 \\pm 0.047$ in week 4", "$+0.057 \\pm 0.064$", "$+0.027 \\pm 0.086$",
              "$-0.051$", "$-0.286 \\pm 0.258$", "$+0.253 \\pm 0.046$",
              "$+0.193 \\pm 0.035$", "0.06\\,\\% a day", "$0.224 \\pm 0.019$"):
        assert s in SOL, s
