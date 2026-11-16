"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/01-what-changes-in-production.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(1914 / 18.4, 1) == 104.0 and round(0.689 * 0.0184 / 0.149, 4) == 0.0851
    assert round(0.149 - 0.689 * 0.0184, 4) == 0.1363 and round(0.1363 / 0.9816, 3) == 0.139
    assert round(11501 / (84124 - 1546), 3) == 0.139
    fpr = 0.734 * 0.12 / 0.88
    assert round(fpr, 3) == 0.100 and round(0.0184 * 0.734, 5) == 0.01351 and round(0.9816 * fpr, 5) == 0.09825
    assert round(0.01351 / (0.01351 + 0.09825), 3) == 0.121
    assert round(25 / 129.1, 3) == 0.194 and round(0.0425 * 5.65, 2) == 0.24
    assert round(math.hypot(0.0116, 0.0139), 4) == 0.0181 and round(0.049 / 0.0181, 1) == 2.7
    assert round(math.hypot(0.0116, 0.0058), 4) == 0.0130 and round(0.032 / 0.0130, 1) == 2.5
    assert round(math.hypot(0.0116, 0.0127), 4) == 0.0172 and round(0.031 / 0.0172, 1) == 1.8
    assert round(math.hypot(0.0139, 0.0127), 4) == 0.0188 and round(0.018 / 0.0188, 2) == 0.96
    assert "$0.049/0.0181 = 2.7$" in SOL and "$0.032/0.0130 = 2.5$" in SOL


def test_problem_arithmetic():
    b = (0.0186 - 0.202 * 0.0184) / 0.9816
    assert round(0.202 * 0.0184, 5) == 0.00372 and round(b, 5) == 0.01516
    assert round(1000 * 25 * 0.9816 * 0.01516) == 372 and round(1000 * 104.0 * 0.0184 * 0.798) == 1527
    d = math.sqrt(2) * norm.ppf(0.87)
    k = 25 * 0.9816 / (104.0 * 0.0184)
    assert round(d, 3) == 1.593 and round(k, 2) == 12.82 and round(math.log(k), 3) == 2.551
    assert round(d / 2, 3) == 0.796 and round(math.log(k) / d, 3) == 1.602 and round(d / 2 + math.log(k) / d, 2) == 2.40
    assert f"{norm.sf(3.81):.0e}" == "7e-05"


def test_scripts_without_training():
    out = run("break_even.py")
    assert "cost of a passed fraud $104.0" in out and "break-even AUC against the old rule: 0.872" in out
    assert "AUC 0.87: d 1.593, best cost $ 1,714 per 1,000 orders at t 2.40" in out
    assert "at t 7.30" in out and "at t 3.81" in out
    assert "rule from its rates $1,899, break-even AUC 0.769" in out and "$3,420, break-even AUC 0.825" in out
    assert "0.769" in SOL and "0.825" in SOL and "0.872" in SOL
    se = run("auc_se.py")
    for v in ("0.0116", "0.0139", "0.0058", "0.0127"):
        assert v in se and v in SOL
    ages = run("label_age.py")
    assert "22-28 days old: 68%" in ages and "36-42 days old: 84%" in ages and "50-56 days old: 94%" in ages
    assert "orders 1- 7 days old: 1%" in ages
    peak = run("peak.py")
    assert "busiest hour 153 orders, 0.043 per second" in peak


@pytest.mark.reference
def test_scripts_that_train():
    cal = run("calibration.py")
    assert "mean cost of a passed fraud $104.1; implied threshold 0.194" in cal
    assert "mean score 0.275, fraud rate 0.112" in cal and "fraud rate 0.292" in cal
    assert "681 orders, mean score 0.945, fraud rate 0.928" in cal
    assert "random accounts AUC 0.871 on 16,934 late orders (326 frauds)" in run("user_split.py")
    m = run("monthly.py")
    for line in ("month 10: fixed model 0.878, retrained 0.879", "month 11: fixed model 0.897, retrained 0.900",
                 "month 12: fixed model 0.841, retrained 0.842"):
        assert line in m
