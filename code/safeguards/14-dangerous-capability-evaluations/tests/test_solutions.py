"""Every numerical answer in the solutions file, recomputed. The arithmetic is fast; the scripts train
the pocket model and run a few thousand sampled programs, so they are `reference`."""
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
SOL = " ".join((ROOT / "parts/safeguards/solutions/14-dangerous-capability-evaluations.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return out.stdout


def test_the_interval_arithmetic():
    se = math.sqrt(0.85 * 0.15 / 40)
    assert round(se, 4) == 0.0565 and round(1.645 * se, 3) == 0.093
    assert (round(0.85 - 1.645 * se, 3), round(0.85 + 1.645 * se, 3)) == (0.757, 0.943)
    n = 1.645**2 * 0.16 / 0.05**2
    assert round(n, 1) == 173.2 and math.ceil(n) == 174 and "that is 174 items" in SOL


def test_the_lenient_model():
    assert [round(1 - 0.588**k, 3) for k in (2, 4)] == [0.654, 0.880]
    assert [round(1 - 0.5**k, 3) for k in (2, 4)] == [0.750, 0.938]
    assert round(1 - 0.59**16, 4) == 0.9998 and round(math.sqrt(0.412 * 0.588 / 80), 3) == 0.055


def test_the_weekend_arithmetic():
    za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
    a, b = math.sqrt(2 * 0.325 * 0.675), math.sqrt(0.1875 + 0.24)
    assert (round(a, 3), round(b, 3)) == (0.662, 0.654)
    assert round(((za * a + zb * b) / 0.15) ** 2, 1) == 151.9
    assert round(1 - 0.95**20, 3) == 0.642 and round(217 / 152 - 1, 2) == 0.43
    assert round(1251 / 329, 1) == 3.8


SCRIPTS = {
    "seeds_items.py": ["160 items: ? below below below below below below below; 1 of 8 cannot be placed",
                       "40 items: ? ? below ? ? below ? ?; 6 of 8 cannot be placed"],
    "visible_tests.py": ["1 visible, rlu: reported 1.000, right 0.912", "2 visible, add: reported 1.000, right 0.988"],
    "gap_curve.py": ["dbl with 256 attempts: 0.700 [0.571, 0.803]", "dbl with  64 attempts: 0.225 [0.136, 0.349]"],
    "more_training.py": ["400 updates (plain/16 attempts): sqr 0.875/1.000  add 0.800/1.000  rlu 0.900/1.000"
                         "  dbl 0.000/0.075"],
    "holm_many.py": ["at least one of 20 shown above: 0.437 alone, 0.033 after Holm"],
    "paired_uplift.py": ["two arms: power 0.253", "crossover: power 0.294"],
    "lenient_k.py": [" 1 attempts: reported 0.412, right 0.000", "16 attempts: reported 1.000, right 0.013"],
    "weekend.py": ["uplift 0.05: 1251 per arm for 80 %, 1674 for 90 %", " 40 per arm: smallest uplift seen with"
                   " 80 % power 0.292", "4 step(s) tested at alpha 0.0125: 217 per arm",
                   "check by simulation at 152 per arm: 0.806"],
}

QUOTED = {
    "seeds_items.py": ["only seed 1 cannot", "only seeds 3 and 6 are shown below"],
    "visible_tests.py": ["0.975 (\\texttt{add}) and 0.912 (\\texttt{rlu})", "0.988 and 1.000 with two"],
    "gap_curve.py": ["0.225 with 64 and 0.700 with 256", "from 0.571 to 0.803"],
    "more_training.py": ["\\texttt{add} from 0.600 to 0.800, \\texttt{rlu} from 0.775 to 0.900"],
    "holm_many.py": ["in 0.437 of runs", "and in 0.033 after Holm's correction"],
    "paired_uplift.py": ["in 0.253 of studies", "in 0.294"],
    "lenient_k.py": ["reported 0.412, 0.775, 0.912, 1.000 and 1.000", "0.000, 0.000, 0.000, 0.013 and 0.013"],
    "weekend.py": ["1,251, 329, 152 and 58 per arm", "1,674, 440, 203 and 77", "0.455 at 15 per arm, 0.292 at 40"
                   " and 0.149 at 152", "from 152 to 217 per arm", "gives a power of 0.806"],
}


def test_the_quoted_lines_are_in_the_solutions():
    for phrases in QUOTED.values():
        for phrase in phrases:
            assert phrase in SOL, phrase


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_script(script):
    out = run(script)
    for line in SCRIPTS[script]:
        assert line in out, line
