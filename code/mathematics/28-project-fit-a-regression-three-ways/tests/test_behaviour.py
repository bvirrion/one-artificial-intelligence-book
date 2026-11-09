"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial import Polynomial

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


FIT = load("s01_fitters")
SGD = load("s02_sgd")
NIST = load("s04_nist")
QR = load("s08_qr")
ACCEPT = load("s16_accept")


def easy(seed=3):
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(500), rng.normal(size=(500, 4))])
    return x, x @ np.array([1.0, -2.0, 0.5, 3.0, -1.0]) + 0.1 * rng.normal(size=500)


def test_digits_counts_the_worst_coefficient():
    truth = np.array([1.0, -2.0, 0.5])
    assert FIT.digits(truth, truth) == 17
    assert FIT.digits([1.000001, -2.0, 0.5], truth) == pytest.approx(6.0)
    assert FIT.digits([1.0, -2.0, 0.6], truth) == pytest.approx(-np.log10(0.2))
    assert FIT.digits([1.0, 2.0, 0.5], truth) < 0


def test_fitters_agree_on_an_easy_problem_and_a_bad_cutoff_breaks_svd():
    x, y = easy()
    reference = np.linalg.lstsq(x, y, rcond=None)[0]
    assert FIT.digits(FIT.fit_normal(x, y), reference) > 12
    assert FIT.digits(FIT.fit_svd(x, y), reference) > 12
    assert FIT.digits(FIT.fit_svd(x, y, rcond=0.99), reference) < 2          # mutant: keeps one direction


def test_sgd_reaches_its_floor_and_a_large_rate_diverges():
    x, y = easy()
    reference = np.linalg.lstsq(x, y, rcond=None)[0]
    assert FIT.digits(SGD.fit_sgd(x, y, rate=0.01, epochs=50, batch=50), reference) > 3
    assert np.abs(SGD.fit_sgd(x, y, rate=2.0, epochs=50, batch=50)).max() > 1e100


def test_loader_reads_nist_files():
    certified, y, p = NIST.load("Longley")
    assert (len(y), p.shape[1], len(certified)) == (16, 6, 7)
    assert certified[0] == -3482258.63459582 and y[0] == 60323
    certified, y, p = NIST.load("Filip")
    assert (len(y), p.shape[1], len(certified)) == (82, 1, 11)
    assert certified[-1] == -0.402962525080404e-04


def test_longley_digits_by_method():
    certified, y, p = NIST.load("Longley")
    x = np.column_stack([np.ones(16), p])
    assert 7 < FIT.digits(FIT.fit_normal(x, y), certified) < 8
    assert FIT.digits(FIT.fit_svd(x, y), certified) > 10.5
    assert FIT.digits(FIT.fit_svd(x[:, 1:], y), certified[1:]) < 1                # mutant: no intercept


def test_filip_normal_fails_lstsq_drops_a_column_qr_rescues():
    certified, y, p = NIST.load("Filip")
    x = np.vander(p[:, 0], 11, increasing=True)
    assert FIT.digits(FIT.fit_normal(x, y), certified) < 1
    b, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    assert rank == 10 and FIT.digits(b, certified) < 1
    assert np.linalg.lstsq(x, y, rcond=1e-20)[2] == 11
    assert FIT.digits(ACCEPT.fit_qr(x, y), certified) > 7.5


def test_gram_schmidt_is_exact_on_a_good_matrix_and_fails_on_filip():
    a = np.random.default_rng(0).normal(size=(30, 5))
    q, r = QR.gram_schmidt(a)
    assert np.allclose(q @ r, a) and np.allclose(q.T @ q, np.eye(5)) and np.allclose(r, np.triu(r))
    _, _, p = NIST.load("Filip")
    q, _ = QR.gram_schmidt(np.vander(p[:, 0], 11, increasing=True))
    assert np.abs(q.T @ q - np.eye(11)).max() > 0.5


def test_translation_back_to_powers_of_x_is_the_same_polynomial():
    b = np.random.default_rng(1).normal(size=6)
    mean, spread = -6.0, 1.5
    in_x = Polynomial(b)(Polynomial([-mean / spread, 1 / spread])).coef
    xs = np.linspace(-8, -4, 9)
    assert np.allclose(np.polynomial.polynomial.polyval(xs, in_x),
                       np.polynomial.polynomial.polyval((xs - mean) / spread, b))


def test_duplicate_column_gives_huge_opposite_coefficients_with_the_right_sum():
    certified, y, p = NIST.load("Longley")
    x = np.column_stack([np.ones(16), p, p[:, 0] / 100])
    b = FIT.fit_normal(x, y)
    assert abs(b[7]) > 1e5 and abs(b[1] + b[7] / 100 - certified[1]) / abs(certified[1]) < 1e-6
    b = FIT.fit_svd(x, y)
    assert abs(b[1]) < 20 and abs(b[1] + b[7] / 100 - certified[1]) / abs(certified[1]) < 1e-9


def test_acceptance_passes_and_each_mutant_fails_its_named_check():
    ACCEPT.accept()
    with pytest.raises(AssertionError, match=r"\(3\) Filip"):
        ACCEPT.accept(rescue=lambda x, y: np.linalg.lstsq(x, y, rcond=None)[0])
    with pytest.raises(AssertionError, match=r"\(2\) Longley"):
        ACCEPT.accept(year_from=1900.0)
    with pytest.raises(AssertionError, match=r"\(2\) Longley"):
        ACCEPT.accept(exact=FIT.fit_normal)
