"""Every numerical answer in the solutions file, recomputed. Scripts that train or read the run cache are `reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/03-parameter-efficient-fine-tuning.tex").read_text(encoding="utf8").split())
OUT = HERE / "outputs"


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_counts():
    assert 4 * 128 == 512 and 8 * 512 == 4096 and [1024 * r for r in (1, 2, 4, 8, 16)][-1] == 16384
    assert 32 * 128 == 64 * 64
    assert 96 * 2 * 4 * 24576 == 18_874_368 and round(175e9 / 18_874_368) == 9272
    assert 18_874_368 * 2 == 37_748_736 and round(37_748_736 / 2**20, 1) == 36.0
    assert 2 * 8 * 64 * 2 == 2048


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_rank_needed():
    out = run("rank_needed.py")
    for line in ("          2             1  0.47118", "          2             2  0.00000",
                 "         16             1  7.47559", "         16             2  6.19026",
                 "         16             4  4.28373", "         16            16  0.00000"):
        assert line in out, line


def test_eckart_young():
    """The residual equals the tail of the singular values of X times the change."""
    import torch
    from torch import nn

    torch.manual_seed(0)
    nn.Linear(64, 64, bias=False)
    x = torch.randn(256, 64)
    change = 0.1 * torch.randn(64, 16) @ torch.randn(16, 64)
    s = torch.linalg.svdvals(x @ change)
    assert f"{((s[4:] ** 2).sum() / (256 * 64)).item():.5f}" == "4.28373"


def test_problem_arithmetic():
    w, a, ah = 171_264, 4_096, 37_888
    assert w * 4 == 685_056 and a * 4 == 16_384 and 942_848 * 4 == 3_771_392 and 16_384 * 4 == 65_536
    assert round(w / (w - a), 2) == 1.02 and round(w / (w - ah), 2) == 1.28
    assert round(100 * w * 4 / (w * 4 + 100 * a * 4), 1) == 29.5 and round(35e12 / 354e9) == 99 and round(w / a) == 42
    assert w * 4 + 100 * a * 4 == 2_323_456 and w * 4 + 100 * ah * 4 == 15_840_256
    assert round(0.5 * 0.298 / (2.92 + 0.5 * 0.298), 3) == 0.049 and round(0.99 * 0.298 / (2.92 + 0.99 * 0.298), 3) == 0.092
    assert 2 * (4 * 4096 + 2 * 16384) + 33792 == 132_096 and round(100 * 4096 / 132_096, 1) == 3.1
    assert round(0.14 / 0.55, 2) == 0.25 and round(0.32 / 0.55, 2) == 0.58 and round(0.37 / 0.55, 2) == 0.67
    assert round(9 * w / a) == 376 and int(9 * w / ah) == 40
    assert "= 376$ customers" in SOL and "4.3 times less" in SOL


def test_speed_numbers_quoted():
    text = (OUT / "s15_speed.txt").read_text(encoding="utf8")
    assert all(n in text for n in ("2.92", "0.298", "13.13", "0.717", "32,768"))
    assert "0.298 milliseconds against a forward pass of 2.92" in SOL and "0.717 against 13.13" in SOL
    assert "optimiser state of 32\\,768" in SOL


@pytest.mark.reference
def test_mixed_batch():
    out = run("mixed_batch.py")
    assert "mixed batch against each adapter alone: 6.20e-06" in out and "differ by up to 11.31" in out


@pytest.mark.reference
def test_end_row():
    out = run("end_row.py")
    for line in ("LoRA alone                       0.14 0.14 0.16      0.78",
                 "LoRA and the stop token's row    0.18 0.20 0.20      1.00",
                 "LoRA and the whole head          0.32 0.32 0.34      1.00",
                 "rows of the head changed by the second run: 1"):
        assert line in out, line
