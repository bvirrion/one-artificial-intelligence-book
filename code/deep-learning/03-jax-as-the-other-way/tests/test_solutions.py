"""Every numerical answer in the solutions file, recomputed."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/deep-learning/solutions/03-jax-as-the-other-way.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def test_exercise_3():
    x, y = jnp.array([0.0, 1.0, 2.0, 3.0]), jnp.array([1.0, 3.0, 5.0, 7.0])

    def loss(p, x, y):
        return jnp.mean((p["w"] * x + p["b"] - y) ** 2)

    gp, gx = jax.grad(loss, argnums=(0, 1))({"w": jnp.array(1.0), "b": jnp.array(0.0)}, x, y)
    assert float(gp["w"]) == -10.0 and float(gp["b"]) == -5.0
    assert gx.tolist() == [-0.5, -1.0, -1.5, -2.0]
    assert "= -10$" in SOL and "= -5$" in SOL


def test_exercise_2():
    counts = [int(c) for c in re.findall(r"traces (\d+)", run("trace_count.py"))]
    assert counts == [1, 1, 2, 3, 4, 4, 5, 5, 6]
    assert jnp.array(1.0).weak_type and not jnp.array(1.0, dtype=jnp.float32).weak_type
    assert "1, 1, 2, 3, 4, 4, 5, 5" in SOL


def test_exercise_4():
    out = run("fd_best_h.py")
    assert "float32: best h = 2^-8 = 3.9e-03, error 5.3e-05" in out
    assert "float64: best h = 2^-18 = 3.8e-06, error 1.1e-10" in out
    assert math.isclose(1.1920929e-07 ** (1 / 3), 4.9e-3, rel_tol=0.01)
    assert math.isclose((2.220446e-16) ** (1 / 3), 6.1e-6, rel_tol=0.01)


def test_exercise_5():
    out = run("per_example_clip.py")
    for s in ("largest norm 372.5", "median 3.7", "1.294", "0.053", "0.961", "-0.569", "1.124"):
        assert s in out


def test_exercise_6():
    out = run("static_args.py")
    assert [int(c) for c in re.findall(r"traces (\d+)", out)] == [1, 2, 2, 3] and "TypeError" in out


def test_exercise_7():
    out = run("key_reuse.py")
    for s in ("0.2997", "0.0898", "0.9772"):
        assert s in out


def test_exercise_8():
    out = run("break_even.py")
    rows = re.findall(r"slow/fast\s+([\d.]+).*?after\s+(\d+) calls", out)
    assert len(rows) == 3
    assert float(rows[0][0]) > 10 and float(rows[1][0]) > 10 and float(rows[2][0]) < 5
    assert all(20 < int(b) < 3000 for _, b in rows)


@pytest.mark.reference
def test_problem():
    out = run("two_ports.py")
    w = [float(x) for x in re.findall(r"steps, 5 seeds: largest weight gap ([\d.e-]+)", out)]
    assert w == [2.09e-07, 9.54e-07, 3.1e-06]
    assert round(w[1] / 2**-23) == 8
    assert round(2**-26 * 1e8, 2) == 1.49
    assert round(w[1] / w[0], 1) == 4.6 and round(w[2] / w[1], 1) == 3.2
    assert round(math.log(w[1] / w[0]) / math.log(5), 2) == 0.94 and round(math.log(w[2] / w[1]) / math.log(4), 2) == 0.85
    assert round(w[2] * 4**0.85 * 1e5, 1) == 1.0
    assert "tolerance, ten times the largest gap at 500 steps: 9.5e-06" in out
    assert round(0.2 * 1e-5 * 1.75 * 500, 5) == 0.00175
    for s in ("gap 9.06e-04", "95.0 tolerances", "161.6", "167.5", "1.2 tolerances", "0.5 tolerances", "gap 8.88e-16",
              "gap 1.14e-05", "gap 3.84e-06"):
        assert s in out
    assert round(3.84e-6 / 8.88e-16 / 1e9) == 4
    assert round(3e-3 / 9.5e-6) == 316
    assert "= 316$ tolerances" in SOL and "95, 162 and 168" in SOL
