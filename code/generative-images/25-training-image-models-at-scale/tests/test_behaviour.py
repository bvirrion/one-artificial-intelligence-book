"""The chapter's machinery on small cases, with no long run: the bottleneck, the EMA and its
inverted twin, the compute count, deduplication, the global batch and the restart test."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from lab.ddp import digest  # noqa: E402
from lab.gentrain import EMA  # noqa: E402
from s01_ema import TRAIN_X, network, shrink  # noqa: E402
from s02_ema_bug import InvertedEMA  # noqa: E402
from s03_stages import compute  # noqa: E402
from s05_duplicates import COUNTS, with_copies  # noqa: E402
from s06_dedup import deduplicate  # noqa: E402
from s07_ddp import global_batch  # noqa: E402
from s08_checkpoint import run  # noqa: E402


def test_shrink_keeps_range_and_size():
    x = shrink(TRAIN_X[:8], 16)
    assert x.shape == (8, 1, 16, 16) and float(x.min()) >= -1 and float(x.max()) <= 1


def test_the_inverted_ema_follows_the_raw_weights():
    model = network()
    right, wrong = EMA(model, 0.99), InvertedEMA(model, 0.99)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    right.update(model)
    wrong.update(model)
    w = next(model.parameters())
    assert torch.allclose(next(wrong.model.parameters()), w - 0.01, atol=1e-6)
    assert torch.allclose(next(right.model.parameters()), w - 0.99, atol=1e-6)


def test_compute_counts_low_resolution_steps_at_a_quarter():
    assert compute(2000, True) == 500 and compute(4500, True) == 3000 == compute(3000, False)


def test_deduplication_removes_the_planted_copies():
    data = with_copies()
    assert len(data) == 5000 + int(COUNTS.sum()) == 7125
    assert len(deduplicate(data)) <= len(data) - int((COUNTS - 1).sum())


def test_every_rank_draws_the_same_global_batch():
    a = global_batch(torch.Generator().manual_seed(3))
    b = global_batch(torch.Generator().manual_seed(3))
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_the_restart_keeps_the_ema_only_when_saved():
    full = run()
    assert digest(full["ema"]) == digest(run(30)["ema"])
    assert digest(full["ema"]) != digest(run(30, keep_ema=False)["ema"])
