"""What chapter 18's helpers claim, on small cases checked by hand: lifetimes, peaks, valid
orders, the training graph's recomputation, first fit and the allocator's size rules."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from alloc import MIB, Allocator, OutOfMemory, segment_size  # noqa: E402
from chain import UP, S, every, extra_flops, training_step  # noqa: E402
from liveness import Node, greedy_order, is_valid, live_bytes, peak, topological_orders  # noqa: E402
from s10_arena import first_fit  # noqa: E402

DIAMOND = {"a": Node(1), "b": Node(4, ("a",)), "c": Node(2, ("a",)), "d": Node(1, ("b", "c"))}


def test_liveness():
    assert live_bytes(DIAMOND, ("a", "b", "c", "d"), keep=("d",)) == [1, 5, 7, 7]
    assert sorted(topological_orders(DIAMOND)) == [("a", "b", "c", "d"), ("a", "c", "b", "d")]
    assert not is_valid(DIAMOND, ("a", "d", "b", "c"))
    assert is_valid(DIAMOND, greedy_order(DIAMOND, ("d",)))


def test_training_graph():
    graph, order = training_step(4)
    assert is_valid(graph, order) and extra_flops(graph) == 0
    graph, order = training_step(4, every(1, 4))
    assert is_valid(graph, order) and extra_flops(graph) == 4 * UP
    assert peak(*training_step(4)) == 25 * S                   # 5n + 5 block outputs
    graph, order = training_step(4, every(2, 4))
    assert is_valid(graph, order) and extra_flops(graph) == 2 * (2 * UP + UP)


def test_first_fit():
    order = ("a", "b", "c", "d")
    offsets, size = first_fit(DIAMOND, order, ("d",))
    assert size == peak(DIAMOND, order, ("d",)) == 7
    assert offsets["b"] == 0 and offsets["c"] == 4


def test_allocator():
    assert segment_size(1) == 2 * MIB and segment_size(5 * MIB) == 20 * MIB
    assert segment_size(11 * MIB) == 12 * MIB
    alloc = Allocator(capacity=40 * MIB)
    alloc.malloc("a", 100)
    assert alloc.allocated() == 512 and alloc.reserved() == 2 * MIB
    alloc.malloc("b", 5 * MIB)
    alloc.free("b")
    alloc.malloc("c", 3 * MIB)                                  # reuses the cached segment
    assert alloc.device_calls == 2
    with pytest.raises(OutOfMemory):
        alloc.malloc("d", 30 * MIB)
