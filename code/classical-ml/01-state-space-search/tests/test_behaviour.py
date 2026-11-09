"""What the chapter claims, run from its steps, including mutants that the chapter's test must catch."""
import importlib.util
import random
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def route(step, capsys):
    m = load(step)
    capsys.readouterr()
    parent, expanded = m.search()
    path = m.walk_back(parent)
    return m, path, expanded


def test_three_programs_of_the_hook(capsys):
    ucs, path_u, exp_u = route("s07_ucs", capsys)
    astar, path_a, exp_a = route("s08_astar", capsys)
    weighted, path_w, exp_w = route("s10_inflated", capsys)
    total = lambda m, path: sum(m.cost(c) for c in path[1:])  # noqa: E731
    assert total(ucs, path_u) == total(astar, path_a) == 38
    assert total(weighted, path_w) > 38
    assert len(exp_w) < len(exp_a) < len(exp_u)


def test_bfs_has_fewest_steps_and_dfs_does_not(capsys):
    _, bfs_path, _ = route("s02_bfs", capsys)
    _, dfs_path, _ = route("s03_dfs", capsys)
    assert len(bfs_path) - 1 == 32
    assert len(dfs_path) > len(bfs_path)


def test_mutant_goal_test_is_only_on_expansion():
    source = (STEPS / "s07_ucs.py").read_text(encoding="utf8")
    assert source.index("if cell == GOAL:") < source.index("for nxt in neighbours(cell):")


def test_property_passes_for_admissible_and_catches_both_mutants():
    p = load("s13_property")
    seeds = range(150)
    assert all(p.trial(s, p.random_share)[0] for s in seeds)
    assert all(p.trial(s, lambda rng, x: {v: y / 2 for v, y in x.items()})[0] for s in seeds)
    inflated = sum(not p.trial(s, lambda rng, x: {v: 3 * y for v, y in x.items()})[0] for s in seeds)
    closed = sum(not p.trial(s, p.random_share, reopen=False)[0] for s in seeds)
    assert inflated > 0, "an inflated heuristic must make the test fail"
    assert closed > 0, "a closed set with an inconsistent heuristic must make the test fail"


def test_closed_set_graph():
    m = load("s12_closed_set")
    assert m.astar(m.EDGES, m.H, "S", "G", reopen=False)[0] == 9
    assert m.astar(m.EDGES, m.H, "S", "G", reopen=True)[0] == 7
    p = load("s13_property")
    exact = p.cost_to_goal(m.EDGES, "G")
    assert all(m.H[v] <= exact[v] for v in m.H), "the heuristic of the figure is admissible"


def test_weighted_bound_on_fresh_mazes(capsys):
    t = load("s11_weighted")
    capsys.readouterr()
    for seed in range(1000, 1020):
        maze = t.make_maze(seed)
        optimal = t.best_first(*maze, 0)[0]
        assert t.best_first(*maze, 1)[0] == optimal
        for w in (1.25, 2, 5):
            assert t.best_first(*maze, w)[0] <= w * optimal


def test_manhattan_is_consistent_on_the_mud_maze(capsys):
    m = load("s08_astar")
    capsys.readouterr()
    for r, row in enumerate(m.MAZE):
        for c, ch in enumerate(row):
            if ch != "#":
                for nxt in m.neighbours((r, c)):
                    assert m.heuristic((r, c)) <= m.cost(nxt) + m.heuristic(nxt)


def test_a_random_graph_has_no_self_loops():
    p = load("s13_property")
    edges = p.random_graph(random.Random(0))
    assert all(v not in out for v, out in edges.items())
