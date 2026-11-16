"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: they rerun the simulated product."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/26-data-science-on-an-ai-product.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(2 * 0.44 - 0.52, 2) == 0.36  # exercise 2
    assert round(0.084 - 0.049, 3) == 0.035 and round(100 * (0.084 / 0.049 - 1)) == 71
    for a, b, q in ((0.0115, 0.0104, 1.11), (0.0087, 0.0075, 1.16),
                    (0.0069, 0.0055, 1.25), (0.0059, 0.0043, 1.37)):
        assert round(a / b, 2) == q  # exercise 4
    assert round(math.sqrt(200 * 0.05 * 0.95)) == 3
    assert round(100 * (1 - 0.089 / 0.105)) == 15  # exercise 6
    assert round(math.sqrt(1 - 0.530**2), 2) == 0.85
    assert round(0.49 / 0.055) == 9  # exercise 7: "nearly ten times"
    assert round(1 / 3, 3) == 0.333 and round(math.acos(0.9) / math.pi, 3) == 0.144
    assert round(8 / 25, 2) == 0.32 and round(math.acos(0.55) / math.pi, 2) == 0.31
    assert round(1 / (math.acos(0.9) / math.pi)) == 7


SCRIPTS = {
    "aa_weeks.py": ["1 weeks: 1.63 ratings per rating user; false alarms of 200: replies 20, "
                    "delta method 12; standard errors 0.0104 and 0.0115",
                    "2 weeks: 2.00", "replies 16, delta method 12; standard errors 0.0075 "
                    "and 0.0087", "4 weeks: 2.54", "replies 29, delta method 7; standard "
                    "errors 0.0055 and 0.0069", "8 weeks: 3.01", "replies 36, delta method "
                    "9; standard errors 0.0043 and 0.0059"],
    "power.py": ["problems solved per user: sd 4.51; to detect +0.05: 255,195 users (8.9 "
                 "times this test)", "conversations per user: sd 4.95; to detect +0.10: "
                 "76,765 users (2.7 times this test)", "to detect +0.010: 10,623 users "
                 "(0.37 times this test)", "to detect +0.005: 42,493 users"],
    "cuped.py": ["correlation of before and during: 0.530; 0.48 of users have nothing",
                 "plain +0.055 [-0.049, +0.160], half-width 0.105",
                 "CUPED +0.070 [-0.019, +0.158], half-width 0.089"],
    "segment_search.py": ["the test: 0 of 20 segments significant",
                          "an A/A test: 2 of 20 segments significant at 5 %: 1 (+0.49, p "
                          "0.034), 6 (+0.48, p 0.044)"],
    "replicate.py": ["first test: shoppers 17589, problems solved per user +0.152 [+0.008, "
                     "+0.295], p 0.038", "second test: shoppers 17525, problems solved per "
                     "user +0.093 [-0.049, +0.235], p 0.199"],
    "dashboard.py": ["correlation of the proxy's and the goal's effects +0.55",
                     "proxy significantly up: 25; of those, goal effect below zero 8, "
                     "significantly below zero 3", "arccos(rho) / pi = 0.32",
                     "shipping on the goal instead: 16 significant wins"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("$2 \\times 0.44 - 0.52 = 0.36$", "$+0.084$", "$+0.049$", "3.5 points, 71\\,\\%",
              "1.63, 2.00, 2.54 and 3.01", "20, 16, 29 and 36 of 200",
              "$0.0115/0.0104 = 1.11$", "$0.0087/0.0075 = 1.16$", "$0.0069/0.0055 = 1.25$",
              "$0.0059/0.0043 = 1.37$", "12, 12, 7 and 9 of 200", "4.51 a user",
              "255\\,195 users, 8.9 times", "76\\,765, 2.7 times", "10\\,623 users, 0.37 times",
              "42\\,493", "from 0.105 to 0.089, 15\\,\\% narrower",
              "$+0.070$ [$-0.019$, $+0.158$]", "$\\rho = 0.530$", "$\\sqrt{1 - 0.530^2} = 0.85$",
              "0.48 of the users", "segments 1 and 6", "$+0.49$", "0.034 and 0.044",
              "$+0.152$ [$+0.008$, $+0.295$], $p$ 0.038",
              "$+0.093$ [$-0.049$, $+0.235$], $p$ 0.199", "1/3$, against 0.335",
              "0.144 against 0.138", "correlate $+0.55$", "25 raise thumbs significantly",
              "8 of those, 0.32", "3 a significantly negative", "gives 0.32 (0.31 at 0.55 exactly)",
              "ships 16 changes"):
        assert s in SOL, s
