"""Every number the solutions print, recomputed along the printed path."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/03-data-parallelism.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          cwd=HERE).stdout


def test_exercise_3():
    assert 37_376 * 4 == 149_504 and 25 * 2**20 == 26_214_400 and 0.01 * 2**20 == 10_485.76
    assert 512 + 16_384 == 16_896 and 3 * 1_024 == 3_072 and 1_024 + 16_384 == 17_408
    assert "$37\\,376 \\times 4 = 149\\,504$ bytes" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_4():
    text = script("accumulate.py")
    assert "loss divided by 1: |added| / |whole| = 4.0000" in text
    assert "loss divided by 4: |added| / |whole| = 1.0000, largest |added - whole| = 2.79e-09" in text
    assert "ratio of norms of 4.0000" in SOL and "$2.79 \\times 10^{-9}$" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_7():
    text = script("adam_first_step.py")
    assert "largest gradient difference 2.79e-09; largest update difference 2.77e-06" in text
    assert "at that entry: gradient -3.43e-08, gradient difference 1.82e-10" in text
    assert "(|g| + eps)^2 = 2.78e-06" in text and "8,951 of 37,376" in text
    assert "$2.77 \\times 10^{-6}$" in SOL and "8\\,951 have" in SOL and round(3e-3 / 1e-8) == 300_000


def test_problem():
    text = script("imbalance.py")
    assert "ratio 1.59" in text and "penalty factor N / P^2 * sum(1 / n_i) = 1.60" in text
    assert 32 / 16 * (1 / 20 + 3 / 4) == 1.6 and 32 / 1.6 == 20
    assert round((1.6 / 32 + 1 / 4096) / (1 / 32 + 1 / 4096), 3) == 1.595
    assert divmod(10**6, 2048) == (488, 576) and round(576 / 10**6 * 100, 3) == 0.058
    assert round(2048 / 576, 1) == 3.6
    assert "measured a ratio of mean squared errors of 1.59" in SOL and "from 1.600 to about 1.595" in SOL
