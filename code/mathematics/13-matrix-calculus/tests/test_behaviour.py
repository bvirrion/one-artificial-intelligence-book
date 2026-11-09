"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth13_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_num_jac_shape_and_values():
    m = load_path("s01_num_jac")
    v = np.array([0.3, -1.1])
    J = m.num_jac(m.f, v)
    assert J.shape == (3, 2)
    assert np.allclose(J, m.jac_f(v), atol=1e-8)


def test_jacobian_of_a_matrix_map_is_the_matrix():
    m = load_path("s02_linear")
    assert np.allclose(m.num_jac(lambda v: m.A @ v, np.array([9.0, -4.0, 2.0])), m.A, atol=1e-7)


def test_chain_rule_order():
    m = load_path("s03_chain")
    v = np.array([-0.4, 0.9])
    assert np.allclose(m.jac_g(m.f(v)) @ m.jac_f(v), m.num_jac(lambda x: m.g(m.f(x)), v), atol=1e-7)


def test_wrong_order_differs_on_square_maps():
    m = load_path("s04_wrong_order")
    whole = m.num_jac(lambda x: m.g(m.f(x)), m.v)
    assert np.allclose(m.right, whole, atol=1e-7)
    assert not np.allclose(m.wrong, whole, atol=0.1)
    assert m.wrong.shape == whole.shape


def test_wrong_shapes_run_then_raise():
    with pytest.raises(ValueError, match="matmul"):
        runpy.run_path(str(STEPS / "s05_wrong_shapes.py"), run_name="__main__")


def test_gradient_is_the_transposed_row():
    m = load_path("s06_convention")
    assert m.J.shape == (1, 3)
    assert np.allclose(m.J[0], m.a, atol=1e-8)


def test_two_ax_only_on_symmetric():
    m = load_path("s07_quadratic")
    general = m.A
    nudged = m.num_jac(lambda v: v @ general @ v, m.x)[0]
    assert np.allclose((general + general.T) @ m.x, nudged, atol=1e-7)
    assert np.abs(2 * general @ m.x - nudged).max() > 1
    symmetric = (general + general.T) / 2
    assert np.allclose(2 * symmetric @ m.x, m.num_jac(lambda v: v @ symmetric @ v, m.x)[0], atol=1e-7)


def test_least_squares_gradient():
    m = load_path("s08_least_squares")
    assert np.allclose(m.formula, m.num_jac(m.loss, m.x)[0], atol=1e-8)
    assert np.allclose(2 * m.e_row * m.row, 2 * m.row[None].T @ np.array([m.e_row]))


def test_least_squares_mutant_is_caught():
    bad = mutated("s08_least_squares", "formula = 2 * A.T @ e", "formula = A.T @ e")
    assert not np.allclose(bad["formula"], bad["num_jac"](bad["loss"], bad["x"])[0], atol=1e-3)


def test_matrix_gradient_has_the_shape_of_w():
    m = load_path("s09_matrix_input")
    assert m.formula.shape == m.W.shape
    assert np.allclose(m.formula, m.nudged, atol=1e-7)


def test_forgotten_transpose_raises():
    with pytest.raises(ValueError, match="matmul"):
        runpy.run_path(str(STEPS / "s10_wrong_transpose.py"), run_name="__main__")


def test_forgotten_transpose_on_square_data_is_silently_wrong():
    m = load_path("s09_matrix_input")
    X = np.random.default_rng(0).normal(size=(3, 3))
    W = np.random.default_rng(1).normal(size=(3, 2))
    Y = np.random.default_rng(2).normal(size=(3, 2))
    assert not np.allclose(2 * X @ (X @ W - Y), 2 * X.T @ (X @ W - Y), atol=1e-3)
    assert m.W.shape == (3, 2)


def test_two_layer_gradients():
    m = load_path("s11_two_matrices")
    assert np.allclose(m.grad_A, m.num_jac(m.loss_A, m.A.ravel())[0].reshape(m.A.shape), atol=1e-7)
    assert np.allclose(m.grad_B, m.num_jac(m.loss_B, m.B.ravel())[0].reshape(m.B.shape), atol=1e-7)


def test_two_layer_mutant_is_caught():
    bad = mutated("s11_two_matrices", "grad_B = 2 * np.outer(A.T @ e, x)", "grad_B = 2 * np.outer(A.T @ e, B @ x)[:, :3]")
    wanted = bad["num_jac"](bad["loss_B"], bad["B"].ravel())[0].reshape(bad["B"].shape)
    assert not np.allclose(bad["grad_B"], wanted, atol=1e-3)


def test_elementwise_is_diagonal():
    m = load_path("s12_elementwise")
    assert np.abs(m.J - np.diag(np.diag(m.J))).max() == 0
    assert np.allclose(m.v @ m.J, m.v * m.slopes, atol=1e-8)


def test_products_without_the_jacobian():
    m = load_path("s13_products")
    v = np.ones(3)
    out = v
    for J in reversed(m.Js):
        out = out @ J
    assert np.allclose(out, v @ m.full)
    u = np.ones(6)
    out = u
    for J in m.Js:
        out = J @ out
    assert np.allclose(out, m.full @ u)


def test_counts_are_exact():
    m = load_path("s14_counts")
    assert m.full_operations(100, 1000) == 99 * 10 ** 9
    assert m.vjp_operations(100, 1000) == 10 ** 8
    assert np.allclose(m.out, m.result, atol=1e-9)


def test_counted_multiplications_match_shapes():
    m = load_path("s14_counts")
    assert m.full_operations(10, 300) / m.vjp_operations(10, 300) == 270


def test_terabytes():
    m = load_path("s15_terabytes")
    assert m.bytes_of_jacobian(10 ** 6, 10 ** 6) == 8 * 10 ** 12


def test_cheat_sheet_every_line():
    m = load_path("s16_cheat_sheet")
    rng = np.random.default_rng(99)
    for _name, _answer, size, fn, grad in m.SHEET:
        x = rng.normal(size=size)
        assert np.allclose(grad(x), m.num_jac(fn, x)[0], atol=1e-7)


def test_cheat_sheet_mutant_is_caught():
    bad = mutated("s16_cheat_sheet", "lambda x: (A + A.T) @ x)", "lambda x: 2 * A @ x)")
    name, _answer, size, fn, grad = bad["SHEET"][2]
    assert name == "x.T A x"
    x = np.random.default_rng(1).normal(size=size)
    assert not np.allclose(grad(x), bad["num_jac"](fn, x)[0], atol=1e-3)
