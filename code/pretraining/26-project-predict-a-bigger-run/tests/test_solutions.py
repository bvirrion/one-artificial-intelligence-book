"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.runcache import PINNED
from lab.scaling import interval_score

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/26-project-predict-a-bigger-run.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
Y = 2.7218


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def test_exercise_arithmetic():
    scores = [interval_score(lo, hi, Y) for lo, hi in ((3.043, 3.296), (2.856, 3.176), (2.744, 3.082),
                                                       (2.756, 2.925), (2.615, 2.780))]
    assert [round(s, 3) for s in scores] == [6.677, 3.004, 0.782, 0.853, 0.165]
    assert round(2.34e13 / 664 / 1e10, 2) == 3.52 and round(2.34e13 / 378 / 1e10, 2) == 6.19
    shares, costs = [], []
    for passes in (1.13, 2, 4, 8):
        worth = (1 + 4.85 * (1 - math.exp(-(passes - 1) / 4.85))) / passes
        shares.append(worth)
        costs.append(2.72 * 0.13 * -math.log(worth))
    assert [round(s, 4) for s in shares[:1]] == [0.9985] and [round(s, 3) for s in shares[1:]] == [0.952, 0.809, 0.588]
    assert [round(c, 4) for c in costs[:1]] == [0.0005] and [round(c, 3) for c in costs[1:]] == [0.017, 0.075, 0.188]
    assert round(3.451 - 3.3801, 3) == 0.071 and round(3.175 - 2.9109, 3) == 0.264 and round(3.016 - 2.8023, 3) == 0.214
    assert round(3.091 - 2.9451, 3) == 0.146 and round(3.383 - 3.3801, 3) == 0.003 and round(3.156 - 3.3801, 3) == -0.224
    assert round(2.856 - 0.183, 3) == 2.673 and round(interval_score(2.673, 3.176, Y), 3) == 0.503
    assert round(267 / 378, 2) == 0.71 and round(112 / 378, 2) == 0.30
    assert round(2.909 - 2.897, 3) == 0.012


def test_the_problem_arithmetic():
    actual = [3.104, 2.951, 2.837, 2.742, 2.668, 2.611]
    a = [3.09, 2.93, 2.80, 2.70, 2.62, 2.55]
    c = [3.11, 2.97, 2.85, 2.76, 2.68, 2.61]
    assert [round(p - y, 3) for p, y in zip(a, actual, strict=True)] == [-0.014, -0.021, -0.037, -0.042, -0.048, -0.061]
    assert round(sum(interval_score(p - 0.02, p + 0.02, y) for p, y in zip(a, actual, strict=True)), 2) == 2.42
    widened = [interval_score(p - 0.048, p + 0.048, y) for p, y in zip(a, actual, strict=True)]
    assert round(sum(widened) / 6, 3) == 0.139 and round(widened[-1], 3) == 0.356
    assert max(abs(p - y) for p, y in zip(c, actual, strict=True)) < 0.0195
    assert round(sum(interval_score(p - 0.02, p + 0.02, y) for p, y in zip(c, actual, strict=True)) / 6, 3) == 0.040

    def expected(h, alpha=0.1):
        phi, tail = math.exp(-h * h / 2) / math.sqrt(2 * math.pi), 0.5 * math.erfc(h / math.sqrt(2))
        return 2 * h + 4 / alpha * (phi - h * tail)

    grid = {1.0: 5.333, 1.2: 4.644, 1.4: 4.267, 1.645: 4.125, 1.8: 4.171, 2.0: 4.340, 2.5: 5.080}
    assert {h: round(expected(h), 3) for h in grid} == grid and min(grid, key=grid.get) == 1.645


PINNED_RUNS = {
    "forecasters.py": ["A            0.037      1/6       0.040           0.403",
                       "B            0.094      6/6       0.600           0.600",
                       "C            0.011      6/6       0.193           0.193"],
    "loo_groups.py": ["13 runs in 6 groups of size and length",
                      "hoffmann  leave one run out 0.088; leave one group out 0.114",
                      "kaplan    leave one run out 0.060; leave one group out 0.071",
                      "line      leave one run out 0.101; leave one group out 0.132"],
    "seed_one.py": ["seed 1 only, 6 runs   kaplan  2.925 (2.832 to 3.293), width 0.460, actual inside False",
                    "seed 1 only, 6 runs   line    2.909 (2.588 to 3.849), width 1.261, actual inside True",
                    "all 13 runs           line    2.897 (2.744 to 3.082), width 0.338, actual inside False"],
    "coverage.py": ["kaplan   G1 on 4,194,304       predicted 3.451 (3.383 to 3.623); actual 3.3801",
                    "kaplan   G3 on 4,194,304       predicted 3.175 (3.052 to 3.395); actual 2.9109",
                    "kaplan   G4 on 4,194,304       predicted 3.016 (2.919 to 3.265); actual 2.8023",
                    "kaplan   G5 on 1,048,576       predicted 3.315 (3.255 to 3.354); actual 3.3155",
                    "kaplan   G5 on 2,097,152       predicted 3.091 (3.063 to 3.207); actual 2.9451",
                    "kaplan   1 of 5 inside", "hoffmann 2 of 5 inside", "line     2 of 5 inside",
                    "line     G1 on 4,194,304       predicted 3.156 (3.040 to 3.495)"],
    "widen.py": ["kaplan   widened   2.822 to 3.176  inside False  score 2.361",
                 "hoffmann bootstrap 3.043 to 3.296  inside False  score 6.677",
                 "hoffmann widened   3.043 to 3.384  inside False  score 6.765",
                 "line     bootstrap 2.744 to 3.082  inside False  score 0.784",
                 "line     widened   2.730 to 3.082  inside False  score 0.523"],
    "add_one.py": ["add G1 on 4,194,304     2.908 (2.842 to 3.045), error +0.187, cold     38 s",
                   "add G3 on 4,194,304     2.859 (2.788 to 3.030), error +0.138, cold    112 s",
                   "add G4 on 4,194,304     2.822 (2.769 to 3.031), error +0.100, cold    267 s",
                   "add G5 on 1,048,576     2.920 (2.854 to 3.116), error +0.198, cold    114 s",
                   "add G5 on 2,097,152     2.857 (2.778 to 3.031), error +0.135, cold    249 s"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(PINNED_RUNS))
def test_exercise_runs(script):
    out = run(script)
    for line in PINNED_RUNS[script]:
        assert line in out, line


def test_the_solutions_quote_the_runs():
    for phrase in ("$0.253 + 6.424 = 6.677$", "$0.320 + 2.684 = 3.004$", "$0.338 + 0.444 = 0.782$",
                   "$0.169 + 0.684 = 0.853$", "scores its width, 0.165", "assume $3.52 \\times 10^{10}$ a second",
                   "achieved $6.19 \\times 10^{10}$", "by a factor of 1.76",
                   "0.9985 at 1.13 passes, 0.952 at 2, 0.809 at 4 and 0.588 at 8", "0.0005, 0.017, 0.075 and 0.188 nats",
                   "the floor form errs 0.114, Kaplan's 0.071 and the line 0.132",
                   "Kaplan's form predicts 2.925, from 2.832 to 3.293, 0.460 wide",
                   "the line predicts 2.909, from 2.588 to 3.849, 1.261 wide", "the thirteen-run line's 0.784",
                   "by 0.071, 0.264, 0.214 and 0.146", "G1 falls 0.003 below its interval", "low for G1 by 0.224",
                   "Kaplan's interval becomes 2.822 to 3.176, the floor form's 3.043 to 3.384 and the line's 2.730 to 3.082",
                   "Kaplan's from 3.009 to 2.361 and the line's from 0.784 to 0.523", "6.677 to 6.765",
                   "gives 2.673 to 3.176", "scores its width, 0.503", "2.822, error $+0.100$", "0.71 of the big run's 378",
                   "$+0.138$ for 112 seconds, 0.30 of it", "$+0.135$ for 249", "$+0.187$ for 38 seconds",
                   "interval score 0.403", "score falls to 0.139", "0.356 on the last", "score 0.040",
                   "$4.125\\sigma$ at 1.645"):
        assert phrase in SOL, phrase
    assert '"' not in SOL  # no straight double quotes
