"""The numbers the solutions quote, recomputed by their scripts."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout


@pytest.mark.parametrize(("script", "expected"), [
    ("ends.py", ("TD errors           1.4000  0.3500  0.5000  1.1600  1.1400  0.1200",
                 "GAE at lambda 0     1.4000  0.3500  0.5000  1.1600  1.1400  0.1200",
                 "return minus V      2.1200  0.8000  0.5000  2.2832  1.2480  0.1200",
                 "GAE at lambda 1     2.1200  0.8000  0.5000  2.2832  1.2480  0.1200")),
    ("horizon.py", ("exact    8.7 steps, rule 1/(1 - gamma lambda)    9.2", "exact   16.3 steps, rule 1/(1 - gamma lambda)   16.8",
                    "exact   49.7 steps, rule 1/(1 - gamma lambda)   50.3", "exact   99.5 steps, rule 1/(1 - gamma lambda)  100.0",
                    "exact    6.4 steps, rule 1/(1 - gamma lambda)    6.9")),
    ("updates.py", ("256 moves per update, 585 updates", "160 moves per update, 625 updates", "800 moves per update, 125 updates",
                    "4000 moves per update, 25 updates")),
    ("best_lambda.py", ("N =     1: best lambda 0.50", "N =    10: best lambda 0.50", "N =   100: best lambda 0.50",
                        "N =   256: best lambda 0.80", "N =  1000: best lambda 0.80",
                        "N = 10000: best lambda 0.95, error 0.0934 0.0170 0.0024 0.0010 0.0008 0.0011")),
    ("cut_value.py", ("at move 0 99.3, at 400 63.4, at 490 9.6, at 499 1.0; mean 80.3", "one cut in 500 moves: 83.5")),
    ("mask_trace.py", ("right      2.97    1.99    1.00   94.12   94.06", "shifted   90.30   90.20   90.10    1.00   94.06")),
    ("telescope.py", ("GAE 0.810923; (1 - lambda) sum of lambda^(k-1) k-step advantages 0.810923",)),
    ("bias_zero.py", ("critic errors [ 1.388 -1.517  2.842  1.452  1.687]", "error per action [ 0.4719 -0.1387]", "bias^2 0.0932")),
])
def test_script(script, expected):
    out = " ".join(run(script).split())
    for text in expected:
        assert " ".join(text.split()) in out


def test_weekend_by_hand():
    gl = 0.9 * 0.5
    a5, a2 = 0.12, 0.5
    a4 = 1.14 + gl * a5
    a3 = 1.16 + gl * a4
    a1 = 0.35 + gl * a2
    a0 = 1.4 + gl * a1
    assert [round(x, 4) for x in (a4, a3, a1, a0)] == [1.194, 1.6973, 0.575, 1.6587]
    targets = [a0 + 0.5, a1 + 1.0, a2 + 1.5, a3 + 0.2, a4 + 0.4, a5 + 0.6]
    assert a0 == pytest.approx(1.65875)
    assert [round(x, 3) for x in targets] == [2.159, 1.575, 2.0, 1.897, 1.594, 0.72]
    assert round(gl**3, 4) == 0.0911
    assert round(1 / (1 - 0.99 * 0.947), 1) == pytest.approx(16.0, abs=0.1)
    assert 1 / (1 - 0.99 * 0.985) >= 40 > 1 / (1 - 0.99 * 0.984)
    assert [round(1 / (1 - 0.99 * lam), 1) for lam in (0.8, 0.9, 0.95)] == [4.8, 9.2, 16.8]
