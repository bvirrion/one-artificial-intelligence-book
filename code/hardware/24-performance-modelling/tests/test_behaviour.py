"""Chapter 24's helpers and model steps behave as the text says: the laptop is chapter 5's
roofs, a timed step runs on one thread, the fitted helper reads s04, s06's schedule is bounded by
its two ends, and s10's decode is memory-bound at long context."""
import contextlib
import importlib
import io
import sys
from pathlib import Path

import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def quiet(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return importlib.import_module(name)


def test_laptop_and_fitted():
    from fitted import fitted
    from laptop import laptop, shape
    hw = laptop()
    assert hw.peak_flops == pytest.approx(151.1e9) and hw.bandwidth == pytest.approx(24.0e9)
    f = fitted()
    assert 0.2 <= f.utilisation <= 1 and 0 < f.op_overhead < 1e-3 and f.peak_flops == hw.peak_flops
    cfg, B, T = shape(64, 2, 2, 16, 64)
    assert (cfg.d, cfg.layers, cfg.block_size, B, T) == (64, 2, 64, 16, 64)


def test_trainer_runs_on_one_thread():
    import torch
    from laptop import shape, trainer
    step = trainer(*shape(16, 2, 1, 2, 8))
    step()
    step()
    assert torch.get_num_threads() == 1


def test_schedule_between_its_ends():
    s06 = quiet("s06_overlap")
    serial = s06.compute + s06.comm
    for size in (0, 1e5, 1e6, float("inf")):
        assert max(s06.compute, s06.comm) <= s06.schedule(size) <= serial + 1e-12
    assert s06.schedule(float("inf")) == pytest.approx(serial)
    assert sum(g[1] for g in s06.grads) == 4 * s06.parameters(s06.BASE)["total"]


def test_decode_memory_bound_at_long_context():
    s10 = quiet("s10_two_designs")
    cache = s10.decode(64)[1]
    assert cache.flops == cache.nbytes  # one FLOP per byte in bf16
    assert s10.B.compute_time(s10.decode(1024)) < s10.A.compute_time(s10.decode(1024))
