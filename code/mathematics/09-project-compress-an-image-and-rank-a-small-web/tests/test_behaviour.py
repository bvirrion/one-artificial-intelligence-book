"""The project's acceptance test, and mutants that must make it fail."""
import importlib.util
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"
BASE = {0: [1], 1: [2], 2: [0, 3], 3: [2, 4], 4: [2, 3, 5], 5: [2, 6], 6: [5], 7: [5, 6]}
DANGLING = {**BASE, 6: []}
TRAP = {**BASE, 5: [6], 6: [5]}


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth09_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant", "__file__": str(STEPS / f"{step}.py")}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_acceptance_1_error_equals_tail():
    m = load_path("s04_error")
    for k in (1, 5, 20, 50, 100):
        measured = np.linalg.norm(m.photo - m.compress(k))
        assert measured == pytest.approx(np.sqrt((m.S[k:] ** 2).sum()), abs=1e-9)


def test_acceptance_2_rank_vector():
    m = load_path("s15_acceptance")
    assert np.abs(m.r - m.direct).max() < 1e-8
    assert max(abs(m.r[m.index[name]] - m.theirs[name]) for name in m.names) < 1e-8
    assert m.r.sum() == pytest.approx(1)
    assert (m.r > (1 - m.d) / m.n).all()


def floor_ok(r, d=0.85):
    return (r >= (1 - d) / len(r) - 1e-12).all()


def test_acceptance_2_on_small_webs():
    m = load_path("s12_damping")
    for links in (BASE, DANGLING, TRAP):
        r, _ = m.pagerank(m.link_matrix(links))
        graph = nx.DiGraph()
        graph.add_nodes_from(links)
        graph.add_edges_from((a, b) for a, bs in links.items() for b in bs)
        theirs = nx.pagerank(graph, alpha=0.85, tol=1e-12, max_iter=2000)
        assert max(abs(r[i] - theirs[i]) for i in links) < 1e-8
        assert r.sum() == pytest.approx(1)
        assert floor_ok(r)


def test_acceptance_3_clip_mutant_fails():
    m = load_path("s05_no_clip")
    assert m.clipped.astype(int).max() <= 255
    assert np.sqrt(((m.photo - m.clipped) ** 2).mean()) < 25
    bad = mutated("s05_no_clip", "clipped = np.clip(rebuilt, 0, 255).astype(np.uint8)",
                  "clipped = rebuilt.astype(np.int32).astype(np.uint8)")
    assert np.sqrt(((bad["photo"] - bad["clipped"]) ** 2).mean()) > 25


def test_acceptance_3_dangling_mutant_fails():
    bad = mutated("s12_damping", "r[dangling].sum() / n", "0")
    r, _ = bad["pagerank"](bad["link_matrix"](DANGLING))
    assert abs(r.sum() - 1) > 0.01


def test_acceptance_3_damping_mutant_fails():
    bad = mutated("s12_damping", "(1 - d) / n\n        change", "0\n        change")
    r, _ = bad["pagerank"](bad["link_matrix"](BASE))
    assert not floor_ok(r)


def test_undamped_failures():
    m = load_path("s10_dangling")
    assert m.r.sum() < 0.03
    m = load_path("s11_trap")
    assert m.r[[5, 6]].sum() > 0.99


def test_stochastic():
    m = load_path("s08_web")
    assert np.allclose(m.L.sum(axis=0), 1)
    m = load_path("s09_power")
    assert np.allclose(m.L @ m.r, m.r, atol=1e-8)


def test_bound_holds_on_the_real_graph():
    m = load_path("s16_iterations")
    for d in (0.5, 0.85, 0.99):
        assert m.steps_at(d) < np.log(1e-10) / np.log(d)


def test_byte_count():
    m = load_path("s06_bytes")
    assert m.original / (21360 * 4) == pytest.approx(3.2, abs=0.01)
