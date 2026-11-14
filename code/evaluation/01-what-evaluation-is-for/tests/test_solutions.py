"""Every numerical answer in the solutions file, recomputed. Scripts that load the cached assistants are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/01-what-evaluation-is-for.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(math.hypot(0.021, 0.021), 3) == 0.030
    cov = (2 * 0.021 ** 2 - 0.017 ** 2) / 2
    assert round(cov, 5) == 0.00030 and round(cov / 0.021 ** 2, 2) == 0.67 and "correlation of $0.00030/0.021^2 = 0.67$" in SOL
    assert round(sum((0.823, 0.988, 0.625, 0.749, 0.883, 1.000)) / 6, 3) == 0.845
    assert round(sum((0.009, 0.008, 0.012, 0.043, -0.008, 0.0)), 3) == 0.064
    assert round(0.8 * 0.891 + 0.2, 3) == 0.913 and round(0.8 * 0.883 + 0.2, 3) == 0.906
    assert round(0.8 * 0.8835 + 0.2, 4) == 0.9068
    assert round((932 + 804) / 12000, 3) == 0.145 and round(128 / 12000, 4) == 0.0107
    assert round(math.sqrt(1736 / 12000 - (128 / 12000) ** 2), 3) == 0.380
    assert round(4809 / 12000, 3) == 0.401 and round(math.sqrt(5181 / 12000 - (4809 / 12000) ** 2), 3) == 0.521
    assert round(1 / math.sqrt(38), 2) == 0.16


def test_rule_probabilities():
    s, mu = 0.3802, 128 / 12000
    assert round(norm.cdf((mu - 0.01) / (s / math.sqrt(600))), 2) == 0.52
    assert round(norm.cdf((mu - 0.01) / (s / math.sqrt(6000))), 2) == 0.55
    assert round(norm.cdf((mu - 0.01 + 1 / 1200) / (s / math.sqrt(600))), 2) == 0.54
    assert round(1.96 * s / math.sqrt(600), 3) == 0.030 and round(1.96 * s / math.sqrt(6000), 4) == 0.0096
    assert round((0.4007 - 0.01) / (0.5207 / math.sqrt(600)), 1) == 18.4
    assert round(norm.cdf(mu / (s / math.sqrt(600))), 2) == 0.75
    assert round((1.96 * s / 0.01) ** 2) == 5553 and "\\approx 5\\,553$ tasks" in SOL


@pytest.mark.reference
def test_exercise_scripts():
    assert "B right A wrong 932 A right B wrong 804 same 10264" in run("task_spread.py")
    out = run("held_out_words.py")
    assert "A 0.684 B 0.714" in out and "mean +0.030 sd 0.015 min -0.003 max +0.053 rule ships B on 19" in out
    out = run("margin.py")
    assert "margin -0.01 ships B on 0.92" in out and "margin +0.04 ships B on 0.03" in out
    out = run("family_rule.py")
    assert "ships B on 5 draws of 20" in out and "'add': 10" in out
    out = run("construct.py")
    assert "seen words, new wording 0.000" in out and "new words, train wording 0.996" in out
    out = run("decision.py")
    assert "tasks for sd of the mean 0.005: 5,783" in out and "B only 4995 SMALL only 186" in out
