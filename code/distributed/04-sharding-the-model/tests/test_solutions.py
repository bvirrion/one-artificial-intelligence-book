"""Every number the solutions print, recomputed along the printed path."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/04-sharding-the-model.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links
PSI, UNITS = 268_672, (36_864, 49_728, 49_728, 49_728, 49_728, 32_896)


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          cwd=HERE).stdout


def test_exercises_1_to_3():
    assert 2 + 12 * 4 + 2 + 1 == 53 and 53 * 4 == 212 and 6 * 4 == 24 and 4 * PSI // 4 * 2 + 24 == 537_368
    assert (10 * PSI, 7 * PSI, 4 * PSI) == (2_686_720, 1_880_704, 1_074_688)
    assert 32_896 + 3 * 49_728 == 182_080 and 182_080 + 4 * 49_728 == 380_992 and 380_992 - PSI == 112_320
    assert 1_993_048 - 7 * PSI == 112_344 and 1_385_944 - 4 * PSI == 24 + 112_320 + 198_912 == 311_256
    assert sum(UNITS) == PSI and all(u % 4 == 0 for u in UNITS)
    assert 4 * PSI * 3 // 4 * 2 == 1_612_032 and PSI - 36_864 == 231_808
    assert 2 * 231_808 == 463_616 and 1_074_688 + 463_616 == 1_538_304 and 3 * 231_808 == 695_424
    assert 1_612_032 + 695_424 == 2_307_456
    assert "$311\\,256 = 24 + 112\\,320 + 198\\,912$" in SOL and "$1\\,538\\,304$" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_4():
    text = script("same_sums.py")
    assert "after   1 steps: two halves 1.72e-05" in text and "after  40 steps: two halves 8.66e-03" in text
    assert "after 100 steps: two halves 7.66e-02, four quarters 4.74e-02; last losses 5.2933 5.2933 5.2933" in text
    assert "$7.66 \\times 10^{-2}$ after 100" in SOL and "$4.74 \\times 10^{-2}$" in SOL and "($5.2933$)" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_5():
    text = script("tp_partial.py")
    assert "2.05e-05" in text and "of 7.77e-04" in text and "largest |sum - whole| 1.46e-11" in text
    norms = [float(x) for x in re.findall(r"norm (\S+) of", text)]
    assert all(2.9e-4 < n < 3.5e-4 for n in norms) and "$1.46 \\times 10^{-11}$" in SOL


def test_exercises_6_and_7():
    text = script("every_other.py")
    assert "none           :   10,793,476" in text and "blocks 0 and 2 :    6,320,644" in text
    assert "blocks 1 and 3 :    6,320,644" in text and "all            :    1,847,812" in text
    per = (10_793_476 - 1_847_812) // 4
    assert per == 2_236_416 and per + 131_072 == 2_367_488 and 10_793_476 - 2 * per == 6_320_644
    assert round((6_320_644 + per) / 1e6, 2) == 8.56 and round((1_847_812 + per) / 1e6, 2) == 4.08
    text = script("gathers.py")
    assert "forward : embeddings, block 0, block 1, block 2, block 3, norm and head" in text
    assert "backward: norm and head, block 3, block 2, block 1, block 0" in text
    assert PSI + 2 * 198_912 == 666_496 and "666\\,496" in SOL


def test_exercise_8():
    d = 64
    assert 3 * (8 * d * d + 5 * d) / (4 * d) == 6 * d + 3.75 == 387.75 and "387.75" in SOL


def test_problem():
    text = script("budget.py")
    assert "one block saves 2,367,488 bytes" in text and "= 2,359,296" in text and "8,192" in text
    assert "model state 16 psi = 1,610.6 GB" in text and "P >= 21" in text
    assert "402.7 GB, never fits" in text and "201.3 GB, never fits" in text
    assert "one layer 2.391 GB, of all 80 layers 191.3 GB" in text and "layer inputs 3.355 GB" in text
    assert "checkpointed: 10.78 GB beside the model state, P >= 24" in text and "no checkpoint: 193.78 GB" in text
    assert "over 2: one layer 1.300 GB, all layers 104.0 GB, never" in text
    assert "over 4: one layer 0.755 GB, all layers 60.4 GB, P >= 88" in text
    assert "over 8: one layer 0.482 GB, all layers 38.6 GB, P >= 40" in text
    assert math.isclose(4 * 2 * 7 / 8 * 2 * 2048 * 10240 / 1e6, 293.6, abs_tol=0.05) and "= 294$\\,MB" in SOL
    assert round(1610.6 / 69.22, 2) == 23.27 and "$P \\ge 1\\,610.6/69.22$" in SOL
