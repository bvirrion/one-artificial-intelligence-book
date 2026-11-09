"""What the chapter claims, run from its steps."""
import importlib.util
import math
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_silent(capsys, step):
    module = load(step)
    capsys.readouterr()
    return module


def test_forward_and_backward_match_differences(capsys):
    m = run_silent(capsys, "s06_backward")
    val = m.evaluate(m.GRAPH, m.INPUTS)
    bar = m.backward(m.GRAPH, val, "L")
    assert bar["w"] == 24.0 and bar["b"] == 12.0
    assert m.forward(m.GRAPH, val, "w")["L"] == 24.0 and m.forward(m.GRAPH, val, "b")["L"] == 12.0


def test_overwrite_halves_and_the_fit_still_converges(capsys):
    m = run_silent(capsys, "s08_trains_anyway")
    val = m.evaluate(m.GRAPH, m.INPUTS)
    assert m.backward(m.GRAPH, val, "L")["w"] == 12.0
    assert val["L"] == 36.0
    assert abs(m.w * 2 + m.b - 1) < 1e-6


def test_diamond_true_and_broken(capsys):
    good = run_silent(capsys, "s09_diamond")
    val = good.evaluate(good.DIAMOND, good.INPUTS)
    assert good.backward(good.DIAMOND, val, "L")["w"] == -4.0
    over = run_silent(capsys, "s10_diamond_overwrite")
    assert over.backward(over.DIAMOND, val, "L")["w"] == 2.0
    dfs = run_silent(capsys, "s11_depth_first")
    assert dfs.backward(dfs.DIAMOND, val, "L")["w"] == 2.0
    assert [n[0] for n in dfs.depth_first(dfs.DIAMOND, "L")] == ["L", "q", "p", "r"]


def test_counts_grow_as_the_chapter_says():
    m = load("s12_counts")
    d1, f1, b1 = m.counted(10)
    d2, f2, b2 = m.counted(100)
    assert (d1, f1, b1) == (420, 231, 42)
    assert d2 / d1 > 90 and f2 / f1 > 80 and b2 / b1 < 10
    assert b2 == 2 * len(m.line_graph(100))


def test_exp_extension_from_exercise_five():
    assert round(2 * math.exp(1), 2) == 5.44


def test_two_points_the_broken_fit_stops_at_one(capsys):
    load("s08b_two_points")
    printed = capsys.readouterr().out
    true_part, broken_part = printed.split("broken gradient:")
    assert "step 100: w = 0.514, b = 1.466, L = 0.000" in true_part
    assert "step 100: w = 1.000, b = 1.000, L = 1.000" in broken_part


def test_post_order_repairs_the_depth_first_walk(capsys):
    source = (STEPS / "s11_depth_first.py").read_text(encoding="utf8")
    old = """            order.append(nodes[name])
            visit(nodes[name][2])
            visit(nodes[name][3])
"""
    new = """            visit(nodes[name][2])
            visit(nodes[name][3])
            order.append(nodes[name])
"""
    assert old in source and "    return order\n" in source
    names = {}
    exec(source.replace(old, new).replace("    return order\n", "    return order[::-1]\n"), names)
    capsys.readouterr()
    val = names["evaluate"](names["DIAMOND"], {"w": 1.0, "x": 2.0, "one": 1.0, "three": 3.0})
    assert names["backward"](names["DIAMOND"], val, "L")["w"] == -4.0
