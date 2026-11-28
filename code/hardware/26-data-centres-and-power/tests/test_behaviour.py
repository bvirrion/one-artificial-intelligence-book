"""Chapter 26's published table on its own: every figure where its ledger row puts it, and the
arithmetic the steps rely on. No step is run."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

import published as p  # noqa: E402


def test_published_figures():
    assert (p.H100_TDP_W, p.DGX_H100_MAX_W, p.GPUS_PER_SERVER, p.SERVER_SHARE_W) == (700, 10_200, 8, 1275)
    assert p.LLAMA_GPUS == 16_384 and p.LLAMA_405B_GPU_HOURS == 30.84e6 and p.LLAMA_TOKENS == 15.6e12
    assert p.GOOGLE_PUE_BY_YEAR[2008] == p.PUE["Google fleet, 2008"] == 1.20
    assert p.GOOGLE_PUE_BY_YEAR[2025] == p.PUE["Google fleet, 2025"] == 1.09
    assert sorted(p.GOOGLE_PUE_BY_YEAR) == list(range(2008, 2026))
    assert all(a >= b for a, b in zip(list(p.GOOGLE_PUE_BY_YEAR.values()),
                                      list(p.GOOGLE_PUE_BY_YEAR.values())[1:], strict=False))


def test_table4_reproduces():
    for chips, days, watts, pue, printed in p.TABLE4.values():
        assert abs(days * 24 * chips * watts * pue / 1e6 / printed - 1) < 0.01


def test_capping_ratios():
    assert p.CAP_INFER[250] == (1.0, 1.0)
    assert round(p.CAP_TRAIN_150W[1] / p.CAP_TRAIN_150W[0], 3) == 0.808
    assert round(p.WATER_J_PER_M3K / p.AIR_J_PER_M3K) == 3420
