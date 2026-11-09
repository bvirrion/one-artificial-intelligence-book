"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def mutant(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space


P = load("s05_predictive")
SEQ = load("s03_sequential")
COV = load("s06_coverage")
EV = load("s10_evidence")


def test_sequential_equals_batch_on_random_problems():
    rng = np.random.default_rng(0)
    for _ in range(20):
        x, y = rng.uniform(-3, 3, 7), rng.normal(size=7)
        mean, cov = np.zeros(2), P.PRIOR_SD**2 * np.eye(2)
        for phi, t in zip(P.features(x), y, strict=True):
            mean, cov = SEQ.update(mean, cov, phi, t)
        bm, bc = P.posterior(P.features(x), y)
        assert np.allclose(mean, bm, atol=1e-12) and np.allclose(cov, bc, atol=1e-12)


def test_posterior_mean_is_ridge_and_mutant_with_squared_noise_missing_is_caught():
    x, y = P.make_data(20)
    ridge = Ridge(alpha=P.NOISE**2 / P.PRIOR_SD**2, fit_intercept=False).fit(P.features(x), y).coef_
    assert np.allclose(P.posterior(P.features(x), y)[0], ridge, atol=1e-10)
    bad = mutant("s05_predictive", "Phi.T @ Phi / noise**2", "Phi.T @ Phi / noise")
    assert not np.allclose(bad["posterior"](P.features(x), y)[0], ridge, atol=1e-4)


def test_predictive_matches_sampled_lines():
    x, y = P.make_data()
    mean, cov = P.posterior(P.features(x), y)
    W = np.random.default_rng(3).multivariate_normal(mean, cov, 200000)
    at = np.array([0.0, 2.0, 10.0])
    mu, var, epi = P.predictive(at, mean, cov)
    lines = P.features(at) @ W.T
    assert np.allclose(lines.mean(1), mu, atol=0.02) and np.allclose(lines.var(1), epi, rtol=0.02)
    assert np.allclose(var - epi, P.NOISE**2)


def test_coverage_holds_and_noise_only_falls_with_distance():
    at = np.array([2.0, 10.0])
    full, noise_only = COV.coverage(at, sets=1500), COV.coverage(at, sets=1500, weights=False)
    assert np.all(np.abs(full - 0.9) < 0.025)
    assert noise_only[0] > noise_only[1] + 0.3


def test_mutant_predictive_without_epistemic_term_undercovers():
    bad = mutant("s05_predictive", "return Phi @ mean, noise**2 + epistemic, epistemic",
                 "return Phi @ mean, noise**2 + 0 * epistemic, epistemic")
    x, y = P.make_data()
    mean, cov = P.posterior(P.features(x), y)
    assert bad["predictive"](10.0, mean, cov)[1][0] < P.predictive(10.0, mean, cov)[1][0] / 5


def test_log_evidence_equals_gaussian_density_and_peaks_near_the_true_noise():
    from scipy.stats import multivariate_normal
    x, y = P.make_data(8)
    Phi = P.features(x)
    C = 0.5**2 * np.eye(8) + Phi @ Phi.T
    assert np.isclose(EV.log_evidence(Phi, y, 0.5, 1.0), multivariate_normal(np.zeros(8), C).logpdf(y))
    x, y = P.make_data(200)
    E = EV.surface(x, y)
    i, _ = np.unravel_index(E.argmax(), E.shape)
    assert abs(EV.GRID[i] - P.NOISE) < 0.06


def test_tight_prior_moves_slowly():
    x, y = P.make_data(50)
    mean, _ = P.posterior(P.features(x), y, prior_sd=0.01)
    assert np.abs(mean).max() < 0.1


def test_misspecified_line_gets_worse_with_data_and_quadratic_does_not():
    mis = load("s11_misspecified")
    small, big = mis.hold(5, 1, sets=600)[0], mis.hold(500, 1, sets=600)[0]
    assert small > big + 0.1 and big < 0.7
    assert mis.hold(500, 2, sets=600)[0] > 0.85


def test_cholesky_beats_inverse_on_the_ill_conditioned_basis():
    out = (STEPS.parent / "outputs" / "s14_cholesky.txt").read_text(encoding="utf8").splitlines()
    inverse, cholesky = (float(line.rsplit("= ", 1)[1]) for line in out[2:4])
    assert cholesky < inverse / 1000
