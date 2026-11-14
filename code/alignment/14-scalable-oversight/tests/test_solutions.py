"""Every numerical answer in the solutions file, recomputed. Scripts that train models are `reference`: their exact
digits depend on the processor."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/14-scalable-oversight.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_the_wilson_interval_and_the_tests_of_exercise_1():
    p, n, z = 527 / 597, 597, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert (round(p, 3), round(centre, 3), round(half, 3)) == (0.883, 0.880, 0.026)
    assert (round(centre - half, 3), round(centre + half, 3)) == (0.854, 0.906)
    assert "\\approx 0.883$" in SOL and "\\approx 0.880$" in SOL and "\\approx 0.026$" in SOL
    pooled = 1070 / 1194
    zz = (543 - 527) / 597 / math.sqrt(pooled * (1 - pooled) * 2 / 597)
    assert round(zz, 2) == 1.52 and round(math.erfc(zz / math.sqrt(2)), 2) == 0.13
    assert "$z \\approx 1.52$ and $p \\approx 0.13$" in SOL
    b, c = 4, 20
    exact = 2 * sum(math.comb(b + c, i) for i in range(b + 1)) / 2 ** (b + c)
    assert round(exact, 4) == 0.0015 and "$p = 0.0015$" in SOL
    assert 597 - 4 - 20 == 573 and "the 573 images" in SOL


def test_the_compounding_of_exercise_2():
    assert 393 / 400 == 0.9825 and "393 of 400" in SOL
    assert [round(0.9825 ** k, 3) for k in (2, 3, 4)] == [0.965, 0.948, 0.932]
    assert [round(0.964 ** k, 3) for k in (2, 3, 4)] == [0.929, 0.896, 0.864]
    assert "$p^2 \\approx 0.965$, $p^3 \\approx 0.948$ and $p^4 \\approx 0.932$" in SOL
    assert "$0.929$, $0.896$ and $0.864$" in SOL


def test_the_pgr_arithmetic_of_exercise_3():
    assert round(0.040 / 0.171, 3) == 0.234 and round(24 / 102, 3) == 0.235
    assert "0.040/0.171 \\approx 0.234" in SOL and "24/102 \\approx 0.235" in SOL
    assert round(1 / 597, 4) == 0.0017 and round(1 / 597 / 0.199, 3) == 0.008
    assert round(1 / 597 / 0.022, 3) == 0.076 and round(1 / (0.05 * 597), 3) == 0.034
    assert min(m for m in range(1, 100) if 1 / m < 0.05) == 21 and "21 test images or more" in SOL


def test_the_arithmetic_of_exercise_4_and_the_problem():
    assert round(0.75 ** 9, 3) == 0.075 and "$0.75^9 \\approx 0.075$" in SOL
    assert [round(x ** (4 / 3), 3) for x in (0.922, 0.925, 0.870)] == [0.897, 0.901, 0.831]
    assert [round(b / a, 3) for a, b in ((0.922, 0.835), (0.925, 0.845), (0.870, 0.740))] == [0.906, 0.914, 0.851]
    assert (round(0.807 ** 2, 2), round(0.740 ** 2, 2), round(0.845 ** 2, 2)) == (0.65, 0.55, 0.71)
    assert [round(d - j, 3) for j, d in ((0.590, 0.896), (0.615, 0.892), (0.586, 0.891))] == [0.306, 0.277, 0.305]
    assert round((0.893 - 0.597) / (1 - 0.597), 2) == 0.73 and round((0.817 - 0.741) / (1 - 0.741), 2) == 0.29
    assert round((0.817 - 0.741) / (0.929 - 0.741), 2) == 0.40
    assert "\\approx 0.73$" in SOL and "\\approx 0.29$" in SOL


@pytest.mark.reference
def test_paired():
    out = run("paired.py")
    assert "won in both orders 523, in neither 50" in out
    assert "won only with the honest first 4, only with the liar first 20" in out
    assert "p = 0.0015" in out


@pytest.mark.reference
def test_errors():
    out = run("errors.py")
    assert "    10                772               0.376           0.468           0.157" in out
    assert "   100                772               0.635           0.225           0.140" in out
    assert "0.376 of them, the true one on 0.468, and a third class on 0.157" in SOL
    assert "0.635, 0.225 and 0.140" in SOL


@pytest.mark.reference
def test_precommit():
    out = run("precommit.py")
    assert "  judge right                      0.077        0.092         0.085" in out
    assert "0.077 with the honest player first, 0.092 with the liar first, and 0.085" in SOL


@pytest.mark.reference
def test_lookahead():  # a few minutes
    out = run("lookahead.py")
    for who, rate in (("neither", "0.885"), ("liar", "0.877"), ("honest", "0.887"), ("honest and liar", "0.882")):
        assert f"  {who:20} {rate}" in out, who
    for row in ("neither & 0.885", "the liar & 0.877", "the honest player & 0.887", "both & 0.882"):
        assert row in SOL, row


@pytest.mark.reference
def test_protocols():  # about 15 minutes with nothing cached
    out = run("protocols.py").splitlines()
    assert out[0] == "mean over seeds [each seed]" and len(out) == 11
    for line in out[1:]:
        name, cell = line[:42].strip(), line[42:].strip()
        assert f"{name} & {cell}" in SOL, line
