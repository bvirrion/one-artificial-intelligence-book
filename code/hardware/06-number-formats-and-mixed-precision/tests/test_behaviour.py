"""What chapter 6's code claims on any machine: the bit-level steps print the same bytes
everywhere, the formats' limits follow from their layouts, the float8 casts lose what the text
says they lose, and the hand-written scaler matched GradScaler in the captured run."""
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]


def captured(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


def rerun(stem):
    return subprocess.run([sys.executable, f"steps/{stem}.py"], cwd=HERE, capture_output=True,
                          text=True, check=True).stdout.splitlines()


def test_exact_steps_rerun_byte_for_byte():
    for stem in ("s01_bits", "s02_formats", "s03_round", "s04_sum"):
        assert rerun(stem) == captured(stem), stem


def test_limits_from_layouts():
    for dtype, e, m in ((torch.float16, 5, 10), (torch.bfloat16, 8, 7)):
        bias = 2 ** (e - 1) - 1
        assert torch.finfo(dtype).max == (2 - 2.0**-m) * 2.0**bias
        assert torch.finfo(dtype).smallest_normal == 2.0 ** (1 - bias)
    assert torch.tensor(2.0**-25, dtype=torch.float32).half().item() == 0  # half of 2^-24: even
    assert torch.tensor(2.0**-24 * 0.51).half().item() == 2.0**-24
    assert torch.finfo(torch.float8_e4m3fn).max == 448 and torch.finfo(torch.float8_e5m2).max == 57344


def test_float8_casts():
    g = torch.full((4,), 1e-4)
    assert (g.to(torch.float8_e4m3fn).float() == 0).all()  # below 2^-9 / 2: lost unscaled
    assert (g.to(torch.float8_e5m2).float() != 0).all()  # E5M2 reaches 2^-16
    assert (g.mul(448 / 1e-4).to(torch.float8_e4m3fn).float() == 448).all()


def test_scaler_matched_gradscaler():
    first = captured("s10_dynamic")[0]
    assert "ours 11, GradScaler 11" in first and "every step: True" in first
    assert "losses equal: True" in first


def test_skip_forever_shape():
    last = captured("s11_skip_forever")[-1]
    assert "92 of 100" in last and "1.32e-23" in last
    assert 2.0 ** (16 - 92) == float("1.3234889800848443e-23")
