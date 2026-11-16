"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: they rerun the generated worlds."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/23-causal-inference.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 1
    assert round(math.log(1.116), 4) == 0.1098 and round(math.log(0.968), 4) == -0.0325
    assert round(math.log(1.116) - math.log(0.968), 4) == 0.1423
    assert round(100 * 0.080 / 0.110) == 73
    # exercise 2
    assert round(0.63 / 0.213, 2) == 2.96 and round(31.65 - 31.02, 2) == 0.63
    # exercise 3
    assert 28**2 == 784 and round(784 / 118, 1) == 6.6 and round(math.sqrt(19 / 8.5), 1) == 1.5
    # exercise 5
    assert round(0.107 * 15 / 52, 3) == 0.031
    # exercise 7
    assert round(0.5 / 0.213, 2) == 2.35 and round(1 / 0.213, 2) == 4.69
    assert round(6.08 - 3.77, 2) == 2.31 and round(8.38 - 3.77, 2) == 4.61
    # the problem
    assert (40.5 - 14.5) / 52 == 0.5 and round((0.179 - 0.072) * 0.5, 4) == 0.0535
    assert round(sum(range(12, 34)) / 22, 1) == 22.5 and round(22.5 / 52, 3) == 0.433
    assert round(sum(range(12)) / 30, 1) == 2.2 and round(2.2 / 52, 3) == 0.042
    assert round(0.0685 / 0.30, 2) == 0.23
    assert round(0.0551 + 0.0035, 3) == 0.059 and round(0.1136 + 0.0035, 3) == 0.117


SCRIPTS = {
    "propensity_choices.py": ["past_growth C 1000000: +0.0836 [+nan, +nan]",
                              "past_growth C 100: +0.0839 [+0.0638, +0.1356]",
                              "past_growth C 1: +0.1009 [+0.0854, +0.1395]",
                              "past_growth + size C 1000000: +0.0989 [+nan, +nan]",
                              "past_growth + size C 100: +0.0992 [+nan, +nan]",
                              "past_growth + size C 1: +0.1109 [+0.0950, +0.1416]",
                              "[0.05, 0.95]: +0.0841 [+0.0708, +0.1365]",
                              "[0.1, 0.9]: +0.0907"],
    "placebo.py": ["opt-in by growth: placebo growth comparison +0.0285, own trends +0.0028",
                   "coin flip : placebo growth comparison -0.0002, own trends +0.0039"],
    "noisy_confounder.py": ["extra noise 0.00: adjusted mean error +0.0045",
                            "extra noise 0.02: adjusted mean error +0.0099",
                            "extra noise 0.05: adjusted mean error +0.0169",
                            "extra noise 0.10: adjusted mean error +0.0334",
                            "growth comparison mean error +0.0468"],
    "exclusion.py": ["direct effect 0.0: Wald mean +3.77", "direct effect 0.5: Wald mean +6.08",
                     "direct effect 1.0: Wald mean +8.38"],
    "coverage.py": ["growth : the interval holds +0.08 in 0.00",
                    "adjusted : the interval holds +0.08 in 0.80",
                    "weighted : the interval holds +0.08 in 0.47",
                    "own trends : the interval holds +0.08 in 0.87"],
    "problem_bias.py": ["time between the periods' centres 0.500 years; ramp gap 0.390",
                        "0.0 0.00 -0.0035 +0.0001 +0.0000 +0.0006 -0.0038",
                        "0.0 0.15 +0.0551 +0.0586 +0.0586 +0.0346 +0.0548",
                        "0.0 0.30 +0.1136 +0.1172 +0.1172 +0.0685 +0.1133",
                        "1.0 0.00 +0.0468 +0.0045 +0.0146 -0.0012 +0.0472",
                        "1.0 0.30 +0.1640 +0.1217 +0.1317 +0.0668 +0.1643",
                        "2.0 0.00 +0.0562 +0.0067 +0.0285 -0.0010 +0.0569"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("$\\ln 1.116 = 0.1098$", "$\\ln 0.968 = -0.0325$", "$0.1423$",
              "$0.080/0.110 = 73\\,\\%$", "$(31.65 - 31.02)/(0.440 - 0.227) = 0.63/0.213 = "
              "2.96$", "$28^2/(100 + 18) = 784/118 = 6.6$", "$\\sqrt{19/8.5} = 1.5$",
              "($C = 10^6$) gives $+0.0836$", "$C = 100$, $+0.0839$ $[+0.0638, +0.1356]$",
              "$C = 1$, $+0.1009$ $[+0.0854, +0.1395]$",
              "$+0.0989$, $+0.0992$ and $+0.1109$", "$[0.05, 0.95]$, $+0.0841$ "
              "$[+0.0708, +0.1365]$", "$[0.1, 0.9]$, $+0.0907$",
              "placebo growth comparison is $+0.0285$ and the placebo own-trends estimate "
              "$+0.0028$", "$-0.0002$ and $+0.0039$", "$0.107 \\times 15/52 = 0.031$",
              "$+0.0045$ with the panel's own noise, then $+0.0099$, $+0.0169$ and "
              "$+0.0334$", "the growth comparison's is $+0.0468$",
              "$0.5/0.213 = 2.35$", "$4.69$ for $c = 1$", "$+3.77$, $+6.08$ and $+8.38$",
              "the bias is $2.31$ and $4.61$", "0.00 of the 30 worlds",
              "0.80 for adjustment, 0.47 for weighting and 0.87 for own trends",
              "$\\Delta t = 26/52 = 0.500$", "$(0.179 - 0.072) \\times 0.5 = 0.0535$",
              "against $0.0572$ measured", "= 22.5/52 = 0.433$", "= 2.2/52 = 0.042$",
              "$0.390\\,a$", "$+0.0067$", "$+0.0146$ at selection 1 and $+0.0285$ at 2",
              "0.059 for $a = 0.15$ and 0.117 for $a = 0.30$", "0.035 and 0.068",
              "$+0.0472$ against $+0.0468$", "$+0.1643$ against $+0.1640$",
              "$0.0685/0.30 = 0.23$", "($+0.047$ at selection 1, $+0.056$ at 2, against "
              "$+0.0472$ and $+0.0569$ predicted)", "($+0.059$ and $+0.117$)"):
        assert s in SOL, s
