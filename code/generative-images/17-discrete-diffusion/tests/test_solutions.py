"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_arithmetic():
    assert round(0.95 ** 60, 3) == 0.046
    betas = [1 / (16 - t + 1) for t in range(1, 17)]
    a = 1.0
    for t, b in enumerate(betas, 1):
        a *= 1 - b
        assert abs(a - (1 - t / 16)) < 1e-12
    assert round(1 / 0.64, 1) == 1.6 and round(1 / 0.064) == 16
    assert round(2.049 - 1.857, 2) == 0.19 and round((2.049 - 1.857) * 64) == 12
    assert round(3.660 - 2.019, 2) == 1.64 and round(1 - 2.019 / 3.660, 2) == 0.45
    assert round(6.550 / 1.987, 2) == 3.30 and round(3.075 * 1.987, 2) == 6.11
    assert round(6.550 - 3.075 * 1.987, 2) == 0.44 and round(7.338 - 7.273, 2) == 0.07
    assert round(1.049 / 2.043, 2) == 0.51 and round(1.049 / 0.006) == 175
    assert round(0.324 - 0.303, 3) == 0.021 and round(0.324 - 0.256, 3) == 0.068
    assert [round(1 / (2 * n), 4) for n in (1, 2, 3, 4, 8, 16, 32)] == \
        [0.5, 0.25, 0.1667, 0.125, 0.0625, 0.0312, 0.0156]


@pytest.mark.reference
def test_cheap_scripts():
    text = run("incoherence.py")
    for line in (" 1 steps: incoherent 0.4970", " 4 steps: incoherent 0.1231",
                 "32 steps: incoherent 0.0158"):
        assert line in text
    text = run("digits_steps.py")
    for line in ("test digits:  ink 0.296, nearest training digit 16.6",
                 " 1 steps:     ink 0.306, nearest training digit 36.4",
                 "64 steps:     ink 0.310, nearest training digit 28.5"):
        assert line in text
    text = run("bound_variance.py")
    for line in ("uniform t   : mean 2.042, spread of one estimate 0.0397",
                 "stratified t: mean 2.050, spread of one estimate 0.0449",
                 "t = 0.05: integrand 1.698, spread across digits 1.368"):
        assert line in text


@pytest.mark.reference
def test_text_scripts():
    text = run("ar_samples.py")
    assert "autoregressive, 63 calls: 0.819" in text and "masked, 16 calls:       0.313" in text
    text = run("stratified.py")
    assert "stratified times: bound 3.570 +- 0.007 bits per char" in text
    text = run("currency.py")
    assert "masked bound 3.093 +- 0.006, autoregressive 2.043, gap 1.049" in text
    for line in ("  4 steps, 16.0 tokens per step: 0.256 seen", " 16 steps,  4.0 tokens per step: 0.316 seen",
                 "128 steps,  0.5 tokens per step: 0.324 seen"):
        assert line in text
