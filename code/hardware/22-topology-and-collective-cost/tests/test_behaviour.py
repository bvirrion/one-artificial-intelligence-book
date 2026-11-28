"""What chapter 22 claims, on small cases: the fat tree's counts, the two-level rule's
disjoint paths, the ring and tree in netsim equal to the model on a non-blocking switch, the
bisections of s03, and an all-reduce over loopback processes that sums correctly."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from algos import ring, tree  # noqa: E402
from lab.collectives import all_reduce  # noqa: E402
from lab.netsim import Flow, simulate  # noqa: E402
from loopback import run  # noqa: E402
from s01_recall import ring as ring_model  # noqa: E402
from s01_recall import tree as tree_model  # noqa: E402
from s04_fat_tree import pairs, two_level  # noqa: E402
from topo import bisection, diameter, fat_tree, leaf_spine, star, torus  # noqa: E402


def test_fat_tree_counts():
    for k in (4, 6):
        net = fat_tree(k, 1.0)
        kinds = list(net.kinds.values())
        assert kinds.count("host") == k**3 // 4 and kinds.count("switch") == k * k + (k // 2) ** 2
    assert diameter(fat_tree(4, 1.0)) == 6


def test_two_level_paths_are_disjoint():
    net = fat_tree(4, 100e9)
    r = simulate(net, [Flow(a, b, 1e9, path=two_level(a, b)) for a, b in pairs])
    assert max(r.link_bytes.values()) == 1e9 and r.time == pytest.approx(0.01)


def test_algorithms_match_the_model_without_contention():
    net = star(16, 100e9)
    for h in net.overhead:
        net.overhead[h] = 5e-6
    order = [f"h{i}" for i in range(16)]
    for n in (4096, 2**24):
        assert ring(net, order, n)[0] == pytest.approx(ring_model(16, n, 5e-6, 1e-11))
        assert tree(net, order, n) == pytest.approx(tree_model(16, n, 5e-6, 1e-11))


def test_bisections():
    assert bisection(star(16, 1.0)) == pytest.approx(8.0)
    assert bisection(torus((4, 4), 1.0)) == pytest.approx(8.0)
    assert bisection(fat_tree(4, 1.0, uplink=0.25)) == pytest.approx(2.0)
    assert bisection(leaf_spine(4, 4, 1, 1.0)) == pytest.approx(2.0)


def work(group):
    x = torch.full((10,), float(group.rank + 1))
    return [all_reduce(group, x, "sum", a)[0].item() for a in ("ring", "doubling")]


def test_loopback_all_reduce():
    assert run(4, work) == [10.0, 10.0]
