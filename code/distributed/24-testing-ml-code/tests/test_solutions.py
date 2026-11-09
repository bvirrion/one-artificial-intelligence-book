"""The numbers the solutions and the weekend problem quote, recomputed by the exercise scripts."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


SOL = plain("parts/distributed/solutions/24-testing-ml-code.tex")
OUTPUTS = {}


def script(name):
    if name not in OUTPUTS:
        OUTPUTS[name] = subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True,
                                       check=True, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=1800).stdout
    return OUTPUTS[name]


CASES = [
    ("with_property.py", "caught 8 of 10", "the suite catches 8 of 10"),
    ("with_property.py", "positions ignored             caught by test_property\n", "now caught, by the property alone"),
    ("with_property.py", "no residual around attention  survives", "The lost residual and the gradients never cleared still"),
    ("unique_kills.py", "test_shape                        catches 0; alone: -", "The shape test catches 0"),
    ("unique_kills.py", "test_first_loss                   catches 2; alone: -", "the first loss 2"),
    ("unique_kills.py", "test_causal                       catches 4; alone: -", "the causal test 4"),
    ("unique_kills.py", "test_overfits_batch               catches 1; alone: -", "the overfitting test 1"),
    ("unique_kills.py", "test_shifted                      catches 1; alone: targets not shifted",
     "the shifted-targets test 1, alone the targets not shifted"),
    ("unique_kills.py", "test_attention_matches_reference  catches 5; alone: scores not scaled",
     "the differential test 5, alone the scores not scaled"),
    ("unique_kills.py", "test_property                     catches 6; alone: positions ignored",
     "the property 6, alone the positions ignored"),
    ("false_red.py", "p = 0.001: n = 10, 100, 500, 2000 -> 0.010, 0.095, 0.394, 0.865",
     "10 tests give a false red on 1.0 per cent of runs, 100 on 9.5, 500 on 39.4 and 2\\,000 on 86.5"),
    ("false_red.py", "tests of 0.1 % that fit a 1 % false red: 10", "the largest suite under one per cent is 10 tests"),
    ("false_red.py", "p = 0.0001: n = 10, 100, 500, 2000 -> 0.001, 0.010, 0.049, 0.181",
     "100 tests already reach 1.0 per cent and 2\\,000 reach 18.1"),
    ("zero_grad_check.py", "original                 passes", "The original passes"),
    ("zero_grad_check.py", "gradients never cleared  fails: largest difference 2.24e-03", "$2.24 \\times 10^{-3}$"),
    ("zero_grad_check.py", "targets not shifted      fails: largest difference 1.20e-02", "$1.20 \\times 10^{-2}$"),
    ("residual_check.py", "no residual around attention  fails", "the lost residual, which the test was written for"),
    ("residual_check.py", "mask hides the token itself   fails", "and the mask that hides the diagonal"),
    ("residual_check.py", "no mask                       passes", "two mutants fail"),
    # Rounding gaps: exact only on the laptop's processor (test_golden_gap_grows checks them on any machine).
    pytest.param("golden_tolerance.py", "relative gap 7.7e-09", "$7.7 \\times 10^{-9}$ after 20 steps", marks=pytest.mark.reference),
    pytest.param("golden_tolerance.py", "relative gap 2.2e-07", "$2.2 \\times 10^{-7}$ after 60", marks=pytest.mark.reference),
    pytest.param("golden_tolerance.py", "relative gap 2.0e-05", "$2.0 \\times 10^{-5}$ after 200", marks=pytest.mark.reference),
    ("differential.py", "heads split wrongly           differs", "including the heads split wrongly"),
    ("differential.py", "no residual around attention  agrees", "It still agrees with the model whose residual is lost"),
    ("differential.py", "positions ignored             agrees", "and whose positions are ignored"),
    ("differential.py", "original                      agrees", "agrees with the original"),
    ("leak.py", "as split     1267 training and 141 validation documents: no leak",
     "As split, 1\\,267 training and 141 validation documents share no window"),
    ("leak.py", "one planted  validation documents also in training: [3]", "it reports validation document 3"),
    ("weekend.py", "n =   100: r = 0: 1.00e-04; r = 1: 1.00e-02; r = 2: 4.65e-02",
     "$1.00 \\times 10^{-2}$, $3.17 \\times 10^{-3}$ and $1.42 \\times 10^{-3}$"),
    ("weekend.py", "n =  1000: r = 0: 1.01e-05; r = 1: 3.17e-03; r = 2: 2.16e-02",
     "$1.00 \\times 10^{-4}$, $1.01 \\times 10^{-5}$ and $2.01 \\times 10^{-6}$"),
    ("weekend.py", "n =  5000: r = 0: 2.01e-06; r = 1: 1.42e-03; r = 2: 1.26e-02",
     "$4.65 \\times 10^{-2}$, $2.16 \\times 10^{-2}$ and $1.26 \\times 10^{-2}$"),
    ("weekend.py", "f = 0.9: r = 0: 0.100; r = 1: 0.190; r = 2: 0.271", "0.100, 0.190 and 0.271"),
    ("weekend.py", "f = 0.5: r = 0: 0.500; r = 1: 0.750; r = 2: 0.875", "0.500, 0.750 and 0.875"),
    ("weekend.py", "f = 0.1: r = 0: 0.900; r = 1: 0.990; r = 2: 0.999", "0.900, 0.990 and 0.999"),
    ("weekend.py", "f = 1.0: r = 0: 0.000; r = 1: 0.000; r = 2: 0.000", "A bug that always fails, $f = 1$, never slips"),
    ("weekend.py", "r = 0: false red 0.6323", "Without retries a run is falsely red with probability 0.632"),
    ("weekend.py", "r = 1: false red 0.0010, tests rerun per suite run 1.0", "with one retry, 0.0010"),
    ("weekend.py", "days between false reds at 20 runs a day: 0.08", "about every 0.08 days"),
    ("weekend.py", "with one retry: 50.0", "once every 50 days"),
]


@pytest.mark.parametrize("name,printed,phrase", CASES)
def test_case(name, printed, phrase):
    assert phrase in SOL, f"solution no longer says: {phrase}"
    assert printed in script(name), f"{name} no longer prints: {printed}"


def test_one_retry_multiplies_the_budget_by_more_than_a_hundred():
    assert 1.00e-2 / 1.00e-4 >= 100 and 3.17e-3 / 1.01e-5 > 100 and 1.42e-3 / 2.01e-6 > 100
    assert "multiplies the affordable flake rate by more than a hundred" in SOL


def test_golden_gap_grows():
    """The solution's point on any processor: the gap between vector and plain sums grows with the steps, and stays
    far below a golden file's tolerance."""
    gaps = [float(g) for g in re.findall(r"relative gap (\S+)", script("golden_tolerance.py"))]
    assert len(gaps) == 3 and gaps[0] < gaps[1] < gaps[2] < 1e-4
