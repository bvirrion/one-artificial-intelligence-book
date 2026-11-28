"""lab.timing: quantiles, warm-up, interleaving and the ratio interval on a fake clock; the profiler table on torch."""
import itertools

import pytest
import torch
from lab.timing import Timing, interleave, measure, profile_table, ratio_interval


class Clock:
    """A clock that a call advances by a programmed amount."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def work(self, seconds):
        def fn():
            self.now += next(seconds) if hasattr(seconds, "__next__") else seconds
        return fn


def test_quantiles_follow_numpy_linear_rule():
    t = Timing([1.0, 2.0, 3.0, 4.0, 10.0])
    assert t.median == 3.0 and t.q10 == pytest.approx(1.4) and t.q90 == pytest.approx(7.6)
    assert t.ms(0) == "3000 ms [1400, 7600]"


def test_measure_excludes_warmup_and_keeps_the_first_call():
    clock = Clock()
    fn = clock.work(iter([5.0, 1.0, 1.0] + [2.0] * 10))
    t = measure(fn, repeat=10, warmup=3, timer=clock)
    assert t.first == 5.0 and t.n == 10 and t.median == 2.0


def test_interleave_and_ratio():
    clock = Clock()
    a = clock.work(1.0)
    b = clock.work(itertools.cycle([3.0, 3.0, 3.0]))
    runs = interleave({"a": a, "b": b}, rounds=6, repeat=3, warmup=1, timer=clock)
    assert runs["a"].n == 6 and runs["a"].median == 1.0
    est, lo, hi = ratio_interval(runs["a"], runs["b"])
    assert est == lo == hi == 3.0


def test_a_drift_hits_both_sides_of_an_interleaved_comparison():
    """The machine slows down round by round; the ratio of interleaved rounds does not move."""
    clock = Clock()
    speed = itertools.count(1)
    slow = {"k": 1.0}

    def a():
        clock.now += 1.0 * slow["k"]

    def b():
        clock.now += 2.0 * slow["k"]
        slow["k"] = 1.0 + next(speed) / 10

    runs = interleave({"a": a, "b": b}, rounds=5, repeat=1, warmup=0, timer=clock)
    est, lo, hi = ratio_interval(runs["a"], runs["b"])
    assert est == pytest.approx(2.0) and lo == pytest.approx(2.0) and hi == pytest.approx(2.0)


def test_ratio_needs_paired_rounds():
    with pytest.raises(ValueError):
        ratio_interval(Timing([1.0]), Timing([1.0, 2.0]))


def test_profile_table_sees_the_matrix_product():
    a = torch.randn(64, 64)
    rows = profile_table(lambda: (a @ a).relu().sum(), steps=2, warmup=1, profile_memory=True)
    names = {r["name"]: r for r in rows}
    assert names["aten::mm"]["calls"] == 2 and names["aten::mm"]["self_bytes"] == 2 * 64 * 64 * 4
    assert rows == sorted(rows, key=lambda r: (-r["self_s"], r["name"]))
