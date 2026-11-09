"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


EX = HERE / "exercises"


def test_exercise_2():
    m = load(HERE / "steps" / "s12_closed_set.py")
    h = dict(m.H, B=5, C=5)
    cost, path, order = m.astar(m.EDGES, h, "S", "G", reopen=False)
    assert (cost, order) == (7, ["S", "B", "A", "C", "G"])
    assert all(h[a] <= c + h[b] for a, out in m.EDGES.items() for b, c in out.items())
    bad = [(a, b) for a, out in m.EDGES.items() for b, c in out.items() if m.H[a] > c + m.H[b]]
    assert sorted(bad) == [("A", "C"), ("S", "B")]


def test_exercise_3():
    states = 1e12 / 165
    assert (4**17 - 1) / 3 <= states < (4**18 - 1) / 3
    assert round(states / 1e9, 2) == 6.06 and 4 * 16 == 64


def test_exercise_4():
    m = load(EX / "goal_at_push.py")
    edges = m.maze_edges(m.MAZE)
    assert m.ucs(edges, (5, 1), (5, 31), True) == m.ucs(edges, (5, 1), (5, 31), False) == 38
    assert m.ucs(m.TRIANGLE, "S", "G", True) == 10 and m.ucs(m.TRIANGLE, "S", "G", False) == 3


def test_exercise_5():
    m = load(EX / "ties.py")
    room = m.empty_room()
    assert m.astar(*room, False) == (56, 741) and m.astar(*room, True) == (56, 57)


@pytest.mark.reference
def test_exercise_5_on_mazes():
    m = load(EX / "ties.py")
    for deep, want in ((False, 411.8), (True, 354.2)):
        runs = [m.astar(*z, deep) for z in m.table.MAZES]
        assert round(sum(n for _, n in runs) / 100, 1) == want
        assert round(sum(c for c, _ in runs) / 100, 1) == 69.3


def test_exercise_6():
    m = load(EX / "diagonals.py")
    rows = m.table_rows()
    assert rows["manhattan"][1] == 71 and round(rows["manhattan"][2], 3) == 1.143
    assert rows["chebyshev"][1] == 0
    assert round(rows["manhattan"][0], 1) == 88.3 and round(rows["chebyshev"][0], 1) == 255.6
    assert round(rows["zero"][0], 1) == 583.9


def test_exercise_7():
    m = load(EX / "tight_bound.py")
    for w in (1.5, 2, 3):
        for optimal in (10, 100, 1000):
            found = m.weighted_astar(*m.graph(w, optimal), "S", "G", w)
            assert found == w * optimal - w + 0.5 and found / optimal <= w
    assert m.weighted_astar(*m.graph(2, 100), "S", "G", 2) == 198.5


def test_exercise_8_counts_and_order():
    m = load(EX / "reexpansions.py")
    for n in (2, 4, 6, 8, 10):
        edges, h = m.family(n)
        cost, count = m.astar(edges, h, "v0", "goal")
        assert count[f"v{n}"] == 2**n
        assert sum(count.values()) == 3 * 2**n - 1
        assert cost == n + edges[f"v{n}"]["goal"]
    edges, _ = m.family(14)
    assert len(edges) == 30
    # The heuristic is admissible and not consistent.
    edges, h = m.family(6)
    tail = edges["v6"]["goal"]
    assert all(h[v] <= tail for v in edges)
    assert any(h[a] > c + h[b] for a, out in edges.items() for b, c in out.items())


def test_weekend_table_and_answers():
    m = load(EX / "warehouse.py")
    cost = m.make_warehouse()
    assert len(cost) == 521 and sum(v == 3 for v in cost.values()) == 235
    jobs = m.orders(cost, 200, 1)
    rows = {w: (e, worst, r, wr) for w, e, worst, r, wr in m.table(cost, jobs, m.WEIGHTS)}
    want = {0: (257.8, 520, 1.0, 1.0), 1: (93.8, 482, 1.0, 1.0), 1.1: (78.2, 454, 1.0, 1.0), 1.25: (55.3, 346, 1.0, 1.0),
            1.5: (41.1, 179, 1.0011, 1.125), 2: (36.2, 122, 1.0130, 1.538), 3: (30.4, 82, 1.1507, 2.625),
            5: (30.0, 75, 1.1585, 2.625)}
    for w, (e, worst, r, wr) in want.items():
        got = rows[w]
        assert (round(got[0], 1), got[1], round(got[2], 4), round(got[3], 3)) == (e, worst, r, wr)
        assert got[3] <= max(w, 1)
    second = {w: worst for w, _, worst, _, _ in m.table(cost, m.orders(cost, 200, 2), m.WEIGHTS)}
    assert (second[1.5], second[2], second[3]) == (119, 127, 101)
    s, t = jobs[0]
    assert (s, t) == ((7, 4), (2, 21))
    assert m.must_expand(cost, s, t) == (26, 22, 15, 22, 36)
    assert m.search(cost, s, t, 1, prefer_deep=True)[1] == 34
    assert round(sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in jobs) / 200, 1) == 27.2
    # The printed path of the exchange rates, from the rounded table.
    assert round((55.3 - 41.1) / 0.11) == 129
    assert round((41.1 - 36.2) / 1.19, 1) == 4.1
    assert round((36.2 - 30.4) / 13.77, 2) == 0.42
    assert round((30.4 - 30.0) / 0.78, 2) == 0.51
    assert round(1 - 93.8 / 257.8, 3) == 0.636 and round(1 - 482 / 520, 3) == 0.073
    assert round(129 / 0.42) in range(250, 350)
    assert round(521 * 165 / 1000) == 86
