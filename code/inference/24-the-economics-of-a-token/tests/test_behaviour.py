"""What chapter 24's steps claim, as properties of their functions: the cost formula scales as one over the
utilisation; a step's time grows with the batch and the context and shrinks with the bandwidth; the largest batch
respects both the memory and the bound; more GPUs hold more; prefill is cheaper than decode on the bound; keeping
keys and values costs in proportion to the time; a blend is a weighted average; the batch tier never exceeds 90 %."""
import contextlib
import io
import runpy
from pathlib import Path

import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / name), run_name="test")


def test_formula_and_amortisation():
    s = step("s02_laptop.py")
    assert s["cost_per_million"](3.0, 3000, 0.25) == pytest.approx(4 * s["cost_per_million"](3.0, 3000))
    assert s["amortised_hourly"](8760.0, 1) == pytest.approx(1.0)


def test_roofline_step():
    s = step("s08_cache.py")
    a100, h100 = s["gpus"]().values()
    t = s["step_seconds"]
    assert t(h100, 2, 1000) > t(h100, 1, 1000) and t(h100, 1, 2000) > t(h100, 1, 1000)
    assert t(h100, 8, 1000) < t(a100, 8, 1000)
    assert t(h100, 8, 1000, n=2) == pytest.approx(t(h100, 8, 1000) / 2)
    b = s["largest_batch"](h100, 1000, 0.05)
    assert t(h100, b, 1000) <= 0.05 and (b + 1) * 1000 * 2 * 32 * 4096 * 2 > 80e9 - 2 * 6.7e9
    assert s["largest_batch"](h100, 1000, 0.001) == 0
    assert s["prefill_per_million"](h100) < s["cost_per_million"](h100, b, 1000)[0]
    assert s["kept_per_million"](h100, 600) == pytest.approx(10 * s["kept_per_million"](h100, 60))


def test_blend_and_batch_tier():
    b = step("s09_blended.py")
    assert b["blended"](1, 0) == b["INPUT"] and b["blended"](0, 1) == b["OUTPUT"]
    assert b["blended"](3, 1) == pytest.approx((3 * b["INPUT"] + b["OUTPUT"]) / 4)
    t = step("s11_batch_tier.py")
    assert ((t["demand"] + t["room"]) <= 0.9 * 19 * 6 + 1e-9).all() and (t["room"] >= 0).all()
