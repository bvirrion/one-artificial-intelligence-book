"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]


def load_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def step14():
    return load_path(CH / "steps" / "s14_all_pairs.py", "mth02_s14")


def test_lists_concatenate_and_arrays_add():
    assert [1.0, 2.0] + [3.0, 4.0] == [1.0, 2.0, 3.0, 4.0]
    assert np.array_equal(np.array([1.0, 2.0]) + np.array([3.0, 4.0]), np.array([4.0, 6.0]))


def test_norm_by_loop_matches_numpy():
    m = load_path(CH / "steps" / "s03_norm.py", "mth02_s03")
    rng = np.random.default_rng(0)
    for d in (2, 5, 500):
        v = rng.normal(size=d)
        assert m.norm(v) == pytest.approx(np.linalg.norm(v))


def test_dot_by_loop_and_mismatch():
    m = load_path(CH / "steps" / "s04_dot.py", "mth02_s04")
    assert m.dot(m.a, m.b) == m.a @ m.b == 12.0
    with pytest.raises(ValueError):
        m.dot(m.a, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="size 2 is different from 3"):
        m.a @ np.array([1.0, 2.0])


def test_angle_formula_at_several_points():
    rng = np.random.default_rng(1)
    for _ in range(20):
        u, v = rng.normal(size=7), rng.normal(size=7)
        law = (u @ u + v @ v - (u - v) @ (u - v)) / 2
        assert u @ v == pytest.approx(law)


def test_cauchy_schwarz_on_many_pairs_and_its_equality_case():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(5000, 9)), rng.normal(size=(5000, 9))
    assert np.all(np.abs((a * b).sum(axis=1)) <= np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    x = rng.normal(size=9)
    assert abs(x @ (3 * x)) == pytest.approx(np.linalg.norm(x) * np.linalg.norm(3 * x))


def test_dot_grows_with_length_and_cosine_does_not():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=6), rng.normal(size=6)
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    assert (10 * a) @ b == pytest.approx(10 * (a @ b))
    assert (10 * a) @ b / (np.linalg.norm(10 * a) * np.linalg.norm(b)) == pytest.approx(cos)


def test_real_table_dot_picks_frequent_words(step14):
    m = step14
    top = m.nearest("acid", m.table @ m.table[m.index["acid"]])
    assert top[:4] == ["the", "a", "of", "and"]
    # Mutant: normalise the rows and the frequent words no longer win.
    assert m.nearest("acid", m.cosines("acid"))[0] == "acids"


def test_norm_tracks_count(step14):
    assert step14.norms[step14.index["the"]] > 20 * step14.norms[step14.index["acids"]]
    assert np.corrcoef(np.log(step14.freq[step14.norms > 0]), np.log(step14.norms[step14.norms > 0]))[0, 1] > 0.8


def test_zero_rows_break_argmax_and_not_the_guard(step14):
    m = step14
    i = m.index["acid"]
    with np.errstate(invalid="ignore"):
        naive = m.table @ m.table[i] / (m.norms * m.norms[i])
    assert m.vocab[np.argmax(naive)] in ("develops", "cdk") and np.isnan(naive).sum() == 2
    # The guard removes the NaN, and argmax then returns the query itself.
    guarded = m.cosines("acid")
    assert not np.isnan(guarded).any() and m.vocab[np.argmax(guarded)] == "acid"
    assert m.cosines("develops") is None


def test_distance_identity_at_several_queries(step14):
    m = step14
    for q in ("acid", "cell", "water"):
        i = m.kept.index(q)
        cos = m.unit @ m.unit[i]
        d2 = ((m.unit - m.unit[i]) ** 2).sum(axis=1)
        assert np.abs(d2 - (2 - 2 * cos)).max() < 1e-12
        assert np.argmin(d2) == np.argmax(cos) == i
        order_c, order_d = np.argsort(-cos)[:50], np.argsort(d2)[:50]
        assert np.array_equal(cos[order_c].round(9), cos[order_d].round(9))


def test_all_pairs_against_a_loop(step14):
    m = step14
    assert m.all_cos.shape == (1998, 1998)
    assert np.abs(np.diag(m.all_cos) - 1).max() < 1e-12
    assert np.abs(m.slow - m.all_cos[:40, :40]).max() < 1e-12


@pytest.mark.parametrize("d", [10, 100, 1000])
def test_random_cosine_spread_is_one_over_root_d(d):
    rng = np.random.default_rng(d)
    a, b = rng.normal(size=(4000, d)), rng.normal(size=(4000, d))
    cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    assert abs(cos.mean()) < 5 / d**0.5 / 4000**0.5
    assert cos.std() == pytest.approx(1 / d**0.5, rel=0.06)
    # Mutant: positive entries break the rule, as the problem says.
    pa, pb = rng.uniform(size=(1000, d)), rng.uniform(size=(1000, d))
    pos = (pa * pb).sum(axis=1) / (np.linalg.norm(pa, axis=1) * np.linalg.norm(pb, axis=1))
    assert pos.mean() > 0.6 and math.isclose(pos.mean(), 0.75, abs_tol=0.1)
