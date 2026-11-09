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
    out = subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


@pytest.mark.parametrize(("script", "expected"), [
    ("clip_cases.py", ("ratio 1.35, A +2: objective +2.40, slope +0.0", "ratio 1.35, A -2: objective -2.70, slope -2.0",
                       "ratio 0.6, A +2: objective +1.20, slope +2.0", "ratio 0.6, A -2: objective -1.60, slope +0.0")),
    ("kl_estimator.py", ("-log r mean 0.04769 sd 0.2974 smallest -0.4055", "r - 1 - log r mean 0.04745 sd 0.0313 smallest +0.0231",
                         "exact KL 0.04747")),
    ("updates.py", ("2400 Adam steps on the policy, each on 256 moves", "660 Fisher-vector products", "moves per run: 61440")),
    ("fisher_kl.py", ("KL 3.030e-02, h'Fh/2 3.450e-02, ratio 0.8781", "ratio 0.9876", "ratio 0.9988")),
    ("ratio_one.py", ("loss -0.1104 (= -mean A -0.1104); approximate KL 0.0, clip fraction 0.0", "gradients: 0.0e+00")),
    ("natural_advantage.py", ("minus the advantages: [0.125473 0.125473 0.125473 0.125473]",)),
    ("weekend.py", ("V [4.5 5.5]", "Q [[4.05, 4.95], [5.95, 5.05]]", "visits [5.5 4.5]", "eta old 4.5000, new 5.6693, gain 1.1693",
                    "per state: [0.27 0. ]", "lemma (new visits [4.3307 5.6693]): 1.1693; surrogate (old visits): 1.4850",
                    "eps 0.4500, alpha (max TV) 0.30, max KL(old || new) 0.2231, C 162.00",
                    "bound C alpha^2 14.58; KL form C KL 36.15; |gain - surrogate| 0.3157",
                    "best step d = 0.0153 (switch 0.5153), guaranteed 0.0378, true gain 0.0746, KL 0.000467")),
])
def test_script(script, expected):
    out = run(script)
    for text in expected:
        assert " ".join(text.split()) in out


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), [
    ("cg_sign.py", ("right : fractions of the full step taken [1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 0.5, 1.0, 1.0, 0.5]; largest KL 0.0093",
                    "sign error: fractions of the full step taken [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; "
                    "largest KL 0.0000")),
    ("max_ratio.py", ("largest ratio 1.06 to 1.53, smallest 0.24 to 0.90; share outside [0.8, 1.2] 0.003 to 0.352",)),
])
def test_slow_script(script, expected):
    test_script(script, expected)


def test_weekend_by_hand():
    assert 4.95**2 / (4 * 162) == pytest.approx(0.0378, abs=1e-4)
    assert 4.95 / 324 == pytest.approx(0.0153, abs=1e-4)
    assert 14.58 / 0.3157 == pytest.approx(46.2, abs=0.1)
    assert 4 * 0.45 * 0.9 / 0.01 == pytest.approx(162)
