"""Every numerical answer in the solutions file, recomputed."""
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from lab.data import load_sample
from lab.trainer import split

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "outputs"


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True).stdout


def test_counts():
    assert 32 * 32 == 1024 and round(3000 * 1024 / 237_130, 1) == 13.0 and round(6000 * 1024 / 237_130, 1) == 25.9
    assert math.ceil(3_710_719 / 1024) == 3624 and round(3_710_719 / 237_130) == 16
    assert round(math.log(512), 3) == 6.238 and round(167_168 / 1024) == 163
    assert round(0.5 / 0.009) == 56 and round(23.796 - math.log(512), 1) == 17.6 and round((23.796 - 6.238) / 0.25) == 70
    assert round((3.28 - 3.08) / 0.123, 1) == 1.6 and round(24.9068 / 6.2383) == 4
    assert round(256 * (0.0214 / 0.005) ** 2, -2) == 4700


def test_unigram_on_random_tokens():
    tok, tokens = load_sample()
    counts = torch.bincount(split(tokens)[0], minlength=512).double() + 0.1
    p = counts / counts.sum()
    ce = -p.log().mean().item()
    assert round(ce, 2) == 9.30 and round(ce - math.log(512), 2) == 3.06 and int((counts < 1).sum()) == 178
    unused = -(p[counts < 1].log()).sum().item() / 512
    assert unused > ce / 2


def test_outputs_quoted_in_solutions():
    gap = (OUT / "s13_gap.txt").read_text(encoding="utf8")
    assert "epochs  21.6  train windows  2.79  val  3.05" in gap and "epochs  25.9  train windows  2.75  val  3.05" in gap
    assert "epochs   2.2  train windows  3.96  val  3.97" in gap and "epochs  13.0  train windows  2.95  val  3.15" in gap
    last = (OUT / "s11_last_position.txt").read_text(encoding="utf8")
    assert "position 0: 4.08, position 31: 3.08, mean 3.153" in last and "standard error of 0.123" in last


@pytest.mark.reference
def test_exercise_scripts():
    assert "flattened: 11.6911; passed as they are: 10.4922, and no error" in script("shape_trap.py")
    out = script("overfit_cases.py")
    for line in ("the lab's setting: passes", "a rate of 1e-5: fails, loss 5.840", "targets not shifted: passes",
                 "targets shuffled across the batch: passes"):
        assert line in out
    out = script("lr_range.py")
    for line in ("step 125  rate 1.2e-03  loss 5.27", "step 200  rate 2.2e-02  loss 4.33", "step 275  rate 4.0e-01  loss 35.97"):
        assert line in out
    out = script("eval_windows.py")
    for line in ("standard deviation 0.0548", "standard deviation 0.0214", "standard deviation 0.0094"):
        assert line in out
    out = script("half_data.py")
    assert "epochs  17.3  train windows  2.80  val  3.55" in out and "epochs  51.8  train windows  2.33  val  3.79" in out
