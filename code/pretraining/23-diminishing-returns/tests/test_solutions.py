"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.runcache import PINNED

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/23-diminishing-returns.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def test_exercise_arithmetic():
    span = 2**5.19
    assert round(span, 1) == 36.5 and round(15 / span, 3) == 0.411
    assert round(0.684 / (15 / span), 2) == 1.66 and round(0.171 / 0.5, 3) == 0.342
    assert round((0.684 / (15 / span)) / 0.342, 1) == 4.9 and round(4 * 0.171, 3) == 0.684
    k = 1.0183 * 0.5084 / (1.0183 + 0.5084)
    kk = 0.1716 * 0.1575 / (0.1716 + 0.1575)
    assert round(k, 4) == 0.3391 and round(kk, 4) == 0.0821
    assert round(1 - 2**-0.3391, 4) == 0.2095 and round(1 - 2**-0.0821, 4) == 0.0553
    assert round(2**-0.3391, 3) == 0.791 and round(2**-0.0821, 3) == 0.945
    assert round(0.300 - 0.289, 3) == 0.011
    assert round(2.8023 - 2.80, 3) == 0.002 and round(2.9109 - 2.90, 3) == 0.011 and round(2.9136 - 2.90, 3) == 0.014
    assert round(0.034 - 0.015, 3) == 0.019 and round(3.29 - 3.16, 2) == 0.13
    n1 = 4 * (0.068 * 0.932 + 0.095 * 0.905) / 0.027**2
    n2 = 4 * (0.085 * 0.915 + 0.092 * 0.908) / 0.007**2
    assert round(0.068 * 0.932 + 0.095 * 0.905, 4) == 0.1494 and round(n1) == 819
    assert round(0.085 * 0.915 + 0.092 * 0.908, 4) == 0.1613 and round(n2) == 13_168
    assert round(n2 * 8, -3) == 105_000 and 405_583 // 64 == 6_337 and round(n2 * 8 / 6_337) == 17
    assert round(3.3801 - 3.3555, 3) == 0.025
    assert round(2.740 - 2.569, 3) == 0.171 and round(2.740 - 2.670, 3) == 0.070 and round(2.670 - 2.569, 3) == 0.101
    assert round(2.6494 - 0.034, 3) == 2.615 and round(2.7035 - 0.034, 3) == 2.670
    assert round(2.70 + 0.034, 2) == 2.73 and round(2.7035 - 2.6698, 3) == 0.034
    assert round(2.6698 - 2.6494, 3) == 0.020 and round(0.034 - 0.020, 3) == 0.014


PINNED_RUNS = {
    "exponent.py": ["a 1.0183, b 0.5084", "aP 0.1716, aD 0.1575", "0.3391", "0.0821",
                    "floor 3.777, a doubling 0.289; Kaplan 3.644, a doubling 0.202",
                    "floor 3.260, a doubling 0.180; Kaplan 3.252, a doubling 0.180",
                    "a doubling 0.113", "a doubling 0.070; Kaplan 2.590, a doubling 0.143",
                    "a doubling 0.044; Kaplan 2.311, a doubling 0.128"],
    "margin.py": ["90% of the eleven runs' |error|: 0.034", "100% of the eleven runs' |error|: 0.046",
                  "G3 seed 1, 4,194,304 tokens  projected 2.8852 -> stop", "G4 seed 1, 4,194,304 tokens  projected 2.7905 -> go on",
                  "G5 seed 1, 2,097,152 tokens  projected 2.9748 -> stop"],
    "refs.py": ["reference G1 seed 1: 6 runs of other sizes, mean -0.015, worst -0.026",
                "reference G1 seed 2: 6 runs of other sizes, mean -0.024", "reference G1 seed 3: 6 runs of other sizes,"
                " mean -0.034, worst -0.045", "reference G3 seed 1: 6 runs of other sizes, mean +0.015",
                "reference G3 seed 2: 6 runs of other sizes, mean +0.001", "reference G4 seed 2: 6 runs of other sizes, "
                "mean +0.000", "reference G4 seed 3: 6 runs of other sizes, mean +0.008"],
    "data_doublings.py": ["a doubling buys 0.191 (floor form) or 0.183 (Kaplan's)", "1.31 to 1.37", "3.16 to 3.29",
                          "0.27 to 0.28", "0.60 to 0.63", "0.56 to 0.58", "1.51 to 1.58", "0.49 to 0.51"],
    "next_form.py": ["  G4   8,388,608  2.23e+13   2.740   2.569        0.95",
                     "  G5   4,194,304  2.35e+13   2.818   2.702        0.75",
                     "  G4   4,194,304  1.11e+13   2.852   2.770        0.65"],
    "saving.py": ["  0.000    66.0%    10.2%          33.0%              6.3%",
                  "  0.034    41.9%     1.8%          21.0%             24.4%",
                  "  0.046    33.7%     0.1%          16.9%             31.8%"],
    "stop_or_scale.py": ["as the reference: 2.6494", "as the reference: 2.7035",
                         "hoffmann: the optimal loss at C/2 = 1.11e+13 is 2.799; doubling it buys 0.082 (0.049 to 0.153)",
                         "kaplan: the optimal loss at C/2 = 1.11e+13 is 2.707; doubling it buys 0.151 (0.141 to 0.164)",
                         "the run's final held-out loss: 2.6698"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(PINNED_RUNS))
def test_exercise_runs(script):
    out = run(script)
    for line in PINNED_RUNS[script]:
        assert line in out, line


def test_the_solutions_quote_the_runs():
    for phrase in ("a share of $15/36.5 = 0.411$", "$k = ab/(a + b) = 0.3391$", "below 0.034 and all eleven below 0.046",
                   "by 0.015, 0.024 and 0.034 on average", "Random tokens at 30\\,\\% cost 1.31 to 1.37 doublings",
                   "$n = 4 \\times 0.1613/0.007^2 = 13\\,168$", "G4 on 8\\,388\\,608 tokens scores best, 0.95",
                   "it stops 41.9\\,\\%, saves 21.0\\,\\%", "the projection is 2.6494; with G1 on half the length, 2.7035",
                   "The run ended at 2.6698"):
        assert phrase in SOL, phrase
