"""Every numerical answer in the solutions file, recomputed. Scripts that load the base model are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/01-what-a-base-model-does.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
Z = NormalDist().inv_cdf


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_decay_estimate():
    assert round(math.exp(-0.01 * 0.002 * 5500), 3) == 0.896
    assert round(0.02 * 128**0.5 * 0.8958, 3) == 0.203


def test_decay_script():
    out = run("decay_factor.py")
    assert "base: shrink factor 0.8958, fresh row 0.226, after training 0.203" in out
    assert "small: shrink factor 0.9512" in out and "factor is 0.9512" in SOL


def test_standard_errors():
    assert round((0.25 / 200) ** 0.5, 3) == 0.035 and round(0.12 / 0.035355, 1) == 3.4
    assert round(0.125 / 0.035355, 1) == 3.5
    assert round((0.25 / 300) ** 0.5, 3) == 0.029 and round(0.07 / (0.25 / 300) ** 0.5, 1) == 2.4
    assert 0.25 / 0.01**2 == 2500 and "= 2\\,500$ tasks of the family" in SOL


def test_window_crop():
    assert round(181.0 - 128) == 53


def test_weekend_problem():
    out = run("suite_size.py")
    for printed in ("rule of three 0.0100, exact 0.0099", "only: 286 per model", "power 0.8: 588 per model",
                    "rule: 600 per model", "wrong replies: 1503", "wrong replies: 2940", "right replies: 756",
                    "n = 300: 0.521", "n = 600: 0.819", "n = 1200: 0.983", "both 3.5%: 0.053"):
        assert printed in out, printed
    assert round(4 * (0.02 * 0.98 + 0.05 * 0.95) / 0.03**2) == 298
    assert round(2 * (Z(0.975) + Z(0.8)) ** 2, 1) == 15.7 and round(2 * (Z(0.975) + Z(0.9)) ** 2, 1) == 21.0
    assert round(16 * 0.515 * 0.485 / 0.03**2) == 4440 and "4\\,440" in SOL
    assert round(-math.log(0.05), 1) == 3.0


@pytest.mark.reference
def test_graders():
    out = run("graders.py")
    assert "exact      base 0.00  babbler 0.00  'ANSWER.' and 'answer, newline, more' 0.00" in out
    assert "forgiving  base 0.00  babbler 0.00  'ANSWER.' and 'answer, newline, more' 1.00" in out


@pytest.mark.reference
def test_digit_rank():
    out = run("digit_rank.py")
    assert "right digit: median rank 7.0, ranked first 0.06" in out
    assert "first digit of the prompt: median rank 5.0, ranked first 0.12" in out
    assert "favourite digit is 2, top in 0.94" in out


@pytest.mark.reference
def test_echo_formats():
    out = run("echo_formats.py")
    for printed in ("A:   forced choice 0.57", "w w w             forced choice 0.61", "the word   forced choice 0.57"):
        assert printed.split()[-1] in out
    assert "0.57 over 300" in out and "forced choice 0.61 over 300" in out


@pytest.mark.reference
def test_length_bias():
    out = run("length_bias.py")
    assert "untrained  equal length 0.51 (724)  right shorter 1.00 (238)  right longer 0.00 (238)" in out
    assert "base       equal length 0.52 (724)  right shorter 0.71 (238)  right longer 0.40 (238)" in out
    assert "echo, equal length 0.73 (55)" in out
