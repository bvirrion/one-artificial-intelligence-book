"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth08_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_loops_and_einsum_agree():
    m = load_path("s02_einsum")
    assert m.total == 12.0
    assert np.array_equal(m.C, m.A @ m.B)


def test_implicit_alphabetical_order():
    m = load_path("s03_rules")
    assert np.allclose(np.einsum("ij,jh", m.A, m.A), (m.A @ m.A).T)
    assert np.array_equal(np.einsum("ij,jk", m.A, m.A), m.A @ m.A)


def test_mini_matches_numpy_and_raises():
    m = load_path("s04_mini")
    A = np.arange(6.0).reshape(2, 3)
    assert np.array_equal(m.mini_einsum("ij,jk->ik", A, A.T), A @ A.T)
    with pytest.raises(ValueError):
        m.mini_einsum("ij,jk->ik", A, A)


def test_mini_mutant_assign_instead_of_add_fails():
    source = (STEPS / "s04_mini.py").read_text(encoding="utf8").split("rng = np.random")[0]
    assert "out[where] += " in source
    bad = {"__name__": "mutant"}
    exec(compile(source.replace("out[where] += ", "out[where] = "), "mutant", "exec"), bad)
    A = np.arange(1.0, 7.0).reshape(2, 3)
    assert not np.array_equal(bad["mini_einsum"]("ij,jk->ik", A, A.T), A @ A.T)


def test_tensor_digits():
    m = load_path("s05_tensor")
    assert m.x.shape == (2, 3, 4)
    assert m.x[1, 2, 3] == 123


def test_batch_dot_and_product():
    m = load_path("s06_batch_dot")
    assert np.allclose(m.by_einsum, m.by_loop)
    m = load_path("s07_batch_product")
    assert np.allclose(m.C, m.A @ m.B)


def test_dropped_letter_is_a_sum():
    m = load_path("s08_dropped")
    assert np.array_equal(m.wrong, m.right.sum(axis=1))


def test_mismatch_raises():
    A, B = np.zeros((2, 3)), np.zeros((4, 5))
    with pytest.raises(ValueError):
        np.einsum("ij,jk->ik", A, B)


def test_swap_silent_when_square_loud_when_distinct():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(2, 3, 3)), rng.normal(size=(2, 3, 3))
    assert not np.allclose(np.einsum("bji,bjk->bik", A, B), np.einsum("bij,bjk->bik", A, B))
    A, B = rng.normal(size=(2, 3, 5)), rng.normal(size=(2, 5, 7))
    with pytest.raises(ValueError):
        np.einsum("bji,bjk->bik", A, B)


def test_chain_counts():
    assert 10 * 100 * 5 + 10 * 5 * 50 == 7500
    A, B, C = np.zeros((10, 100)), np.zeros((100, 5)), np.zeros((5, 50))
    report = np.einsum_path("ij,jk,kl->il", A, B, C, optimize="greedy")[1]
    assert "1.500e+04" in report and "7.500e+05" in report


def test_heads_mutant_transpose_dropped_scrambles():
    source = (STEPS / "s12_heads.py").read_text(encoding="utf8")
    old = '"b t (h e) -> b h t e", h=2'
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, '"b t (h e) -> b t h e", h=2'), "mutant", "exec"), scope)
    assert scope["good"].shape != scope["naive"].shape


def test_reshape_scrambles_and_rearrange_does_not():
    m = load_path("s12_heads")
    assert not (m.naive[0, 0, 1] // 10 == 1).all()
    assert (m.good[0, 0, 1] // 10 == 1).all()
    assert np.array_equal(m.good, m.x.reshape(1, 3, 2, 4).transpose(0, 2, 1, 3))


def test_patches_round_trip():
    m = load_path("s13_patches")
    assert np.array_equal(m.back, m.crop)
    assert np.array_equal(m.patches[5], m.crop[16:32, 16:32])


def test_real_lines():
    m = load_path("s14_real_lines")
    assert m.gram.shape == (6, 5)
    assert np.abs(m.cos).max() <= 1
    assert m.total == pytest.approx(np.trace(m.Z.T @ m.Z / 6))
