"""Every numerical answer in the solutions file, recomputed. Scripts that train or read the run cache are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/02-supervised-fine-tuning.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_retokenise():
    out = run("retokenise.py")
    assert "seen  3526 words: cut at the same places 0.71" in out
    assert "new   300 words: cut at the same places 0.74" in out
    assert "0.71 of the 3\\,526 training words, and 0.74 of the 300 new ones" in SOL


def test_stop_token_arithmetic():
    assert f"{math.exp(-15.571):.1e}" == "1.7e-07" and round(math.log(528), 2) == 6.27
    assert round(61 * 8.235, 1) == 502.3 and round(16 * 15.571, 1) == 249.1
    assert round((61 * 8.235 - 16 * 15.571) / 45, 2) == 5.63


def test_mask_scale():
    assert round(61 / 432, 2) == 0.14


def test_epochs():
    assert 1500 * 16 == 24000 and 24000 / 30 == 800 and 24000 / 300 == 80 and 24000 / 3000 == 8
    assert 24000 / 10000 == 2.4 and 24000 / 6 == 4000


def test_problem_arithmetic():
    assert round((0.25 / 50) ** 0.5, 3) == 0.071 and round((0.0475 / 50) ** 0.5, 3) == 0.031
    assert round(0.031 / 0.05, 2) == 0.62 and round(math.log(0.005), 1) == -5.3
    assert [round(math.log(1 - s), 2) for s in (0, 0, 0.04, 0.06, 0.22, 0.44)] == [0, 0, -0.04, -0.06, -0.25, -0.58]
    assert round(3526 * (1 - math.exp(-500 / 3526)), -1) == 470
    assert round(3526 * (1 - math.exp(-10000 / 6 / 3526)), -1) == 1330
    se = {s: (s * (1 - s) / 50) ** 0.5 for s in (0.32, 0.44, 0.52)}
    assert round(0.21 / se[0.32], 1) == 3.2 and round(0.19 / se[0.44], 1) == 2.7 and round(0.26 / se[0.52], 1) == 3.7


@pytest.mark.reference
def test_off_by_one():
    out = run("off_by_one.py")
    assert "one digit   644 sums, right 0.00" in out and "two digits  556 sums, right 0.08" in out
    assert "first characters of the replies: '' 341, '1' 290, '4' 176, 'y' 172" in out


@pytest.mark.reference
def test_rehearsal():
    out = run("rehearsal.py")
    assert "0.25     1000  2.872 -> 3.523" in out and "0.50     3000  2.872 -> 3.191" in out
    assert out.count("0.37  1.00") == 2 and "0.00        0  2.872 -> 6.757                      0.53" in out


@pytest.mark.reference
def test_wording_mix():
    out = run("wording_mix.py")
    for line in ("echo          both wordings  new wording 0.20", "plural        first only     new wording 0.00",
                 "add           first only     new wording 0.18", "compare       first only     new wording 0.90"):
        assert line in out, line


@pytest.mark.reference
def test_data_curve():
    out = run("data_curve.py")
    for printed in ("echo          a   1.31  b  0.07  n for 0.9   1.3e+17  predicted at 10000  0.28  measured 0.38",
                    "first_letter  a   9.63  b  0.60  n for 0.9     2e+03  predicted at 10000  0.96  measured 0.96",
                    "last_word     a   1.09  b  0.02  n for 0.9   2.5e+45  predicted at 10000  0.11  measured 0.32",
                    "plural        a   1.24  b  0.05  n for 0.9   1.7e+20  predicted at 10000  0.25  measured 0.44",
                    "add           a   2.24  b  0.25  n for 0.9   2.1e+05  predicted at 10000  0.78  measured 0.52",
                    "compare       a  29.24  b  1.06  n for 0.9   2.1e+02  predicted at 10000  1.00  measured 1.00",
                    "  10000         0.38         0.96         0.32         0.44         0.52         1.00"):
        assert printed in out, printed
