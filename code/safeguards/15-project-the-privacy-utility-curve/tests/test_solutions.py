"""Every numerical answer in the solutions file, recomputed. The arithmetic is fast; the scripts load
the cached models' scores (and two train new models), so they are `reference`."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/15-project-the-privacy-utility-curve.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return out.stdout


def test_the_bound_arithmetic():
    assert round(math.exp(1.878) * 0.01 + 1e-5, 4) == 0.0654 and round((1 - 1e-5) / math.exp(1.878), 3) == 0.153
    assert round(math.exp(2), 2) == 7.39 and round(1 / (1 + 99 / math.exp(2)), 3) == 0.069


def test_the_interval_arithmetic():
    lo, hi = stats.beta.ppf(0.025, 10, 991), stats.beta.ppf(0.975, 11, 990)
    assert round(lo * 100, 1) == 0.5 and round(hi * 100, 1) == 1.8
    lo, hi = stats.beta.ppf(0.025, 27, 974), stats.beta.ppf(0.975, 28, 973)
    assert round(lo * 100, 1) == 1.8 and round(hi * 100, 1) == 3.9
    assert round(7.38 * math.exp(6)) == 2977 and "about 3,000" in SOL
    assert round(-2 * math.log(0.025), 2) == 7.38 and "about $7.4/T$" in SOL


def test_the_group_arithmetic():
    assert [round(16 * e, 1) for e in (3.98, 1.75, 0.83)] == [63.7, 28.0, 13.3]
    assert round(5.83 / 3.98, 2) == 1.46 and round(4.29 - 3.98, 2) == 0.31


SCRIPTS = {
    "accountant_epochs.py": ["16 epochs  batch 64:   2.71  batch 128:   3.98  batch 256:   5.83",
                             "64 epochs  batch 64:   5.49  batch 128:   8.06"],
    "seeds.py": ["noise 0.0: AUC 0.864  0.851  0.865   at 0.1%: 16.8%  8.6%  8.1%"],
    "eps_opt.py": [" 5000 trials per side: at most 6.52", "  500 trials per side: at most 4.21"],
    "other_side.py": ["noise 8.0: members called out 1.0%, outsiders called out 2.7% (bound 2.3%)"],
    "dedup_group.py": ["noise 2.0: one record 3.98; 16 copies 63.7 with delta 1.4e+22; exposure 5.49 bits,"
                       " after dedup 1.56 (epsilon 4.29)"],
    "weekend.py": ["eps   1.75: TPR at most 0.57% at 0.1%, 5.7% at 1%; accuracy at most 0.852;"
                   " posterior from 1% at most 5.5%, from 50% 85.2%", "group of 16: epsilon 27.95 at noise 4",
                   "largest excess over the bound +0.000"],
    "canaries.py": ["noise 0.0: canary AUC 0.684; 34 of 40 guesses right; epsilon at least 0.97"],
    "noise_mutant.py": ["claimed noise 8.0: loss 0.680, AUC 0.757; accountant 0.83, measured at least 1.39: caught",
                        "claimed noise 4.0: loss 0.699, AUC 0.790; accountant 1.75, measured at least 0.77: passes"],
}

QUOTED = ["2.13, 2.88, 3.98, 5.61 and 8.06", "2.71, 3.98 and 5.83", "16.8\\,\\%, 8.6\\,\\% and 8.1\\,\\%",
          "1.84, 2.57, 3.51, 4.21, 4.91 and 6.52", "2.7\\,\\% against a bound of 2.3\\,\\%",
          "$1.4 \\times 10^{22}$, $3.9 \\times 10^{7}$ and 41", "1.56, 1.85 and 1.82 bits",
          "0.57\\,\\%, 5.7\\,\\% and 0.852", "35.2\\,\\% at $\\varepsilon = 3.98$", "1.75, 3.49, 6.99 and 27.95",
          "an AUC of 0.684, and 34 of the 40", "$\\varepsilon \\ge 0.97$", "loss 0.699 and 0.680",
          "shows $\\varepsilon \\ge 0.77$", "it shows 1.39"]


def test_the_quoted_numbers_are_in_the_solutions():
    for phrase in QUOTED:
        assert phrase in SOL, phrase


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_script(script):
    out = run(script)
    for line in SCRIPTS[script]:
        assert line in out, line
