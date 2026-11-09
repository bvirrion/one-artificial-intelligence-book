"""Every numerical answer in the solutions file, recomputed."""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/deep-learning/solutions/02-pytorch-tensors.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True).stdout


def test_exercise_1():
    x = torch.zeros(1000, 1000, dtype=torch.float64)
    y = x[:10, :10]
    assert y.nbytes == 800 and y.untyped_storage().nbytes() == 8_000_000 and not y.is_contiguous()
    c = y.clone()
    assert c.nbytes == 800 == c.untyped_storage().nbytes() and c.is_contiguous()


def test_exercise_2():
    got = [torch.tensor([1.0, 2]), torch.arange(3), torch.arange(3.0), torch.tensor([1, 2]) * 0.5,
           torch.from_numpy(np.arange(3)), torch.ones(2).double() + 1]
    want = [torch.float32, torch.int64, torch.float32, torch.float32, torch.int64, torch.float64]
    assert [t.dtype for t in got] == want


def test_exercise_3():
    b = torch.zeros(8, 3, 32, 32)
    m = b.permute(0, 2, 3, 1)
    assert b.stride() == (3072, 1024, 32, 1) and m.stride() == (3072, 32, 1, 1024)
    assert 1 * 3072 + 2 * 32 + 3 + 0 == 3139


def test_exercise_4_reference_shape():
    out = run("save_views.py")
    assert "separately, still shared: False" in out and "together, still shared: True" in out


def test_exercise_5():
    assert 2.0**16 * 2**-23 == 0.0078125 and round(0.1 / 0.0078125) == 13 and 13 * 0.0078125 == 0.1015625
    assert round(0.1 * 1024) == 102 and round(102 / 1024, 7) == 0.0996094
    out = run("running_sum_rate.py")
    assert "from  65536: spacing 0.0078125  each add moves by 0.1015625" in out
    assert "from   8192: spacing 0.0009766  each add moves by 0.0996094" in out


def test_exercise_6():
    out = run("uint8_torch.py")
    assert "a - b [246, 10, 0]" in out and "a.sum() 310 torch.int64" in out and "could not infer" in out


def test_exercise_7():
    out = run("neighbours.py")
    assert "neighbouring pairs 1440 still neighbours in one channel 0" in out
    assert "(0, 0, 3)" in out and "(0, 3, 0)" in out


def test_exercise_8_counts():
    assert 1024 * 1024 * 4 / 2**20 == 4 and 1024 * 2048 * 4 / 2**20 == 8
    assert 4096 * 1024 * 4 / 2**20 == 16 and 4096 * 2048 * 4 / 2**20 == 32 and 16 + 2 * 32 == 80


def test_problem():
    img = 3 * 224 * 224
    assert img == 150_528
    w, adam, ema = 1.5e9 * 4 / 1e9, 2 * 1.5e9 * 4 / 1e9, 1.5e9 * 8 / 1e9
    vi, ids = 8000 * img * 8 / 1e9, 1e8 * 8 / 1e9
    total = w + adam + ema + vi + ids
    assert (w, adam, ema) == (6, 12, 12) and round(vi, 2) == 9.63 and ids == 0.8 and round(total, 2) == 40.43
    reach = w + adam + ema + 64 * img * 8 / 1e9 + 1000 * 8 / 1e9
    assert round(64 * img * 8 / 1e6, 2) == 77.07 and round(reach, 2) == 30.08
    assert round(total / reach, 2) == 1.34 and round(total - reach, 2) == 10.36
    assert round(6e-8 / 1e-4, 4) == 0.0006
    assert round(64 * img * 4 / 1e6, 2) == 38.54
    assert round(total / 1.5) == 27 and round(reach / 1.5, 2) == 20.05 and round((reach - 0.0385) / 1.5, 2) == 20.03
    assert round((total - reach) * 1000) == 10357 and round(10357 / 3600, 1) == 2.9


def test_ema_run():
    out = run("ema_precision.py")
    assert "float32: after 100000 steps towards 1.000100, ema = 1.000000" in out
    assert "float64: after 100000 steps towards 1.000100, ema = 1.000100" in out


@pytest.mark.parametrize("s", ["3\\,139", "8\\,002\\,686", "4\\,001\\,556", "1\\,440", "40.43", "1.34"])
def test_numbers_quoted(s):
    assert s in SOL
