"""The numbers the solutions quote, recomputed by their scripts. Two scripts run UCBVI or Q-learning for 10,000
episodes, 15 to 30 seconds each, and are marked reference."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
SOL = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (HERE.parents[2] / f"parts/reinforcement-learning/solutions/{HERE.name}.tex").read_text()).split())


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


CASES = [
    ("budget.py", ("N >= 9,706,173 per pair; check: bound there 0.1000", "N = 10: mean error 0.1331",
                   "N = 15: mean error 0.1026", "N = 20: mean error 0.0841")),
    ("terms.py", ("K = 1e+04: L = 22.3, first term 1.38e+07, second 3.58e+09, bound / (K H) 1.8e+04",
                  "K = 1e+08: L = 31.5, first term 1.95e+09, second 7.15e+09, bound / (K H) 4.55",
                  "K = 1e+10: L = 36.1, first term 2.24e+10, second 9.39e+09, bound / (K H) 0.159")),
    ("lock4.py", ("random: 63.4 over 2,000 locks", "systematic: 5.492 over 20,000 locks")),
    ("quantile_slope.py", ("mean: slope -0.516", "95th percentile: slope -0.514", "worst of 400: slope -0.524")),
    ("omega.py", ("omega 0.55: 900 updates", "omega 0.7: 7,610 updates", "omega 0.85: 890,816 updates",
                  "omega 0.9: 27,150,443 updates", "omega 1: 5.15e+19 updates")),
    ("features.py", ("straight line: best fit misses Q* by 2.740; N = 10: error 7.579; N = 100: error 7.556; N = 1000: "
                     "error 7.561", "line + 0.9^distance: best fit misses Q* by 0.169; N = 10: error 1.941; N = 100: "
                     "error 1.696; N = 1000: error 1.724")),
    ("weekend.py", ("gamma 0.95: minimax count with c = 1 6.2e+09 (7.74e+06 per pair); crude 2.4e+11",
                    "minimax x 8.00; crude x 16.85; measured exponent 0.90 gives x 3.48",
                    "with eps scaled to the horizon (eps = 0.1 x horizon / 20): minimax x 2.00",
                    "mean error at gamma 0.95, N = 1,000: 0.0223", "gamma 0.975, N = 1,000: 0.0422",
                    "gamma 0.975, N = 3,000: 0.0242", "gamma 0.975, N = 3,500: 0.0213")),
]
SLOW = [
    ("optimistic_q.py", ("seed 0: regret after 10,000 episodes 5,069; last 1,000 27.3; steps at the right bank 16,553",
                         "seed 1: regret after 10,000 episodes 5,036; last 1,000 34.4; steps at the right bank 16,265",
                         "seed 2: regret after 10,000 episodes 4,972; last 1,000 18.5; steps at the right bank 16,391")),
    ("scale_sweep.py", ("bonus x 1.0: regret after 10,000 episodes 25,651; last 1,000 2,565.5; smallest bonus 9.7930",
                        "bonus x 0.1: regret after 10,000 episodes 25,713; last 1,000 2,561.0; smallest bonus 0.9870",
                        "bonus x 0.01: regret after 10,000 episodes 2,653", "bonus x 0.001: regret after 10,000 episodes 82",
                        "bonus x 0.0001: regret after 10,000 episodes 24",
                        "bonus x 0.0: regret after 10,000 episodes 25,083")),
]


@pytest.mark.parametrize(("script", "expected"), CASES)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_slow_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_hand_numbers():
    assert round(9_706_173 / 16, -5) == 600_000 and "some 600\\,000 times more" in SOL
    assert round(3.58e9 / 1.38e7, -1) == 260 and "by a factor of 260" in SOL
    assert 4**3 == 64 and 3 * 1.5 + 1 == 5.5
    assert round((1 + math.log(100) / 0.1 * 0.3) ** (1 / 0.3), -1) == 7990 and "about 7\\,990" in SOL
    assert round(2.4e11 / 6.2e9) == 39 and "about 39 times more" in SOL
    assert round(16 * (0.975 / 0.95) ** 2, 2) == 16.85 and round((0.975 / 0.95) ** 2, 3) == 1.053
    assert round(0.0422 / 0.0223, 2) == 1.89 and round(2**0.9, 2) == 1.87
    assert round(1.724 / 0.169, 1) == 10.2 and round(7.561 / 2.740, 1) == 2.8
    assert all(round(q / m, 1) in (2.1, 2.2) for q, m in ((0.2769, 0.1331), (0.0794, 0.0375), (0.0243, 0.0117),
                                                          (0.0083, 0.0038)))
