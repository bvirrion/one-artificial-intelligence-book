"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture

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


LOOP = load("s04_loop")
GMM = load("s05_gmm")
LOG = load("s08_underflow")
ELBO = load("s11_elbo")
START = {"w": np.array([0.5, 0.5]), "mu": np.array([0.0, 1.0]), "sd": np.array([1.0, 1.0])}
X, Z = GMM.groups()


def test_em_never_falls_and_finds_the_planted_components():
    x, _ = LOOP.sample()
    params, history = LOOP.em(x, START)
    assert all(b >= a - 1e-9 for a, b in zip(history, history[1:], strict=False))
    assert np.allclose(params["mu"], LOOP.TRUE["mu"], atol=0.1) and np.allclose(params["w"], LOOP.TRUE["w"], atol=0.02)
    assert history[-1] >= LOOP.loglik(x, **LOOP.TRUE)  # the fit explains this sample at least as well as the truth


@pytest.mark.parametrize("old,new", [
    ("sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / nk)", "sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / len(x))"),
    ('return {"w": nk / len(x)', 'return {"w": nk[::-1] / len(x)'),
])
def test_a_broken_m_step_trips_the_assertion(old, new):
    space = mutant("s04_loop", old, new)
    x, _ = space["sample"]()
    with pytest.raises(AssertionError, match="fell"):
        space["em"](x, START)


def test_cholesky_density_matches_scipy_and_a_wrong_determinant_does_not():
    mu, cov = np.array([0.5, -1.0]), np.array([[1.5, -0.5], [-0.5, 0.5]])
    assert np.allclose(GMM.gauss(X, mu, cov), multivariate_normal(mu, cov).pdf(X))
    bad = mutant("s05_gmm", "np.prod(np.diag(L)))", "np.prod(np.diag(L)) ** 2)")["gauss"]
    assert not np.allclose(bad(X, mu, cov), multivariate_normal(mu, cov).pdf(X))


def test_fit_matches_the_library():
    _, _, history = GMM.fit(X, 3, floor=1e-6)
    model = GaussianMixture(3, n_init=10, tol=1e-8, random_state=0).fit(X)
    assert abs(history[-1] - model.score(X) * len(X)) < 1e-3


def test_bound_plus_gap_is_the_log_likelihood_and_a_bound_without_entropy_is_not():
    w, mu, cov = np.full(3, 1 / 3), X[[0, 1, 2]], np.array([np.eye(2)] * 3)
    r, ll = LOG.log_e_step(X, w, mu, cov)
    q = np.random.default_rng(1).dirichlet(np.ones(3), len(X))
    assert abs(ELBO.elbo(X, q, w, mu, cov) + ELBO.gap(q, r) - ll) < 1e-6
    assert abs(ELBO.elbo(X, r, w, mu, cov) - ll) < 1e-6 and ELBO.gap(q, r) > 0
    bad = mutant("s11_elbo", "(a - np.log(np.clip(q, 1e-300, None)))", "a")["elbo"]
    assert abs(bad(X, q, w, mu, cov) + ELBO.gap(q, r) - ll) > 1


def test_log_domain_survives_where_direct_densities_underflow():
    rng = np.random.default_rng(0)
    Y = np.r_[rng.normal(0, 1, (200, 50)), rng.normal(1.5, 1, (200, 50))]
    w, mu, cov = np.array([0.5, 0.5]), Y[[0, 399]], np.array([0.05 * np.eye(50)] * 2)
    with np.errstate(all="ignore"):
        direct, _ = GMM.e_step(Y, w, mu, cov)
    r, ll = LOG.log_e_step(Y, w, mu, cov)
    assert np.isnan(direct).any() and not np.isnan(r).any() and np.isfinite(ll)
    unshifted = mutant("s08_underflow", "top = a.max(1, keepdims=True)", "top = 0 * a.max(1, keepdims=True)")
    with np.errstate(all="ignore"):
        r_bad, _ = unshifted["log_e_step"](Y, w, mu, cov)
    assert not np.isfinite(r_bad).all()
    near, _ = GMM.e_step(X, np.full(3, 1 / 3), X[[0, 1, 2]], np.array([np.eye(2)] * 3))
    assert np.allclose(near, LOG.log_e_step(X, np.full(3, 1 / 3), X[[0, 1, 2]], np.array([np.eye(2)] * 3))[0])


def test_a_component_on_one_point_crashes_without_a_floor_and_not_with_one():
    Xs = np.r_[X, [[8.0, -3.0]]]
    start = (np.array([0.5, 0.3, 0.2]), np.array([[0.0, 0.0], [3.0, 3.0], [8.0, -3.0]]),
             np.array([np.eye(2), np.eye(2), 0.1 * np.eye(2)]))
    with pytest.raises(np.linalg.LinAlgError):
        GMM.fit(Xs, 3, start=start)
    (w, mu, cov), r, history = GMM.fit(Xs, 3, start=start, floor=1e-6)
    assert np.allclose(mu[2], [8.0, -3.0]) and abs(r[:, 2].sum() - 1) < 1e-6
    assert history[-1] < GMM.fit(Xs, 3, seed=0, floor=1e-6)[2][-1]  # at 1e-6, the collapsed fit scores worse
