"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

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


L = load("s02_laplace")
MH = load("s03_metropolis")
ESS = load("s05_ess")
HA = load("s06_hastings")
CA = load("s07_cavi")
VI = load("s08_vi")
FAR = load("s11_far_point")
MIX = load("s13_cavi_mixture")
X, Y = L.make_data()
_, MEAN, COV, LOG_EV = L.grid_truth(X, Y)
SD = np.sqrt(np.diag(COV))


def prior_only_log_ev(log_joint):
    """With no data the evidence is the prior's mass inside the grid."""
    lj = log_joint(L.W0, L.W1, np.zeros(0), np.zeros(0))
    return np.log(np.exp(lj).sum() * L.CELL)


def test_grid_evidence_without_data_is_the_prior_mass_in_the_box_and_a_missing_normaliser_is_caught():
    box = (norm.cdf(3) - norm.cdf(-2)) * (norm.cdf(4.5) - norm.cdf(-1.5))
    assert abs(prior_only_log_ev(L.log_joint) - np.log(box)) < 3e-3  # the sum counts both edges of the box
    bad = mutant("s02_laplace", " - np.log(2 * np.pi * PRIOR_SD**2)", "")
    assert abs(prior_only_log_ev(bad["log_joint"]) - np.log(box)) > 1


def test_laplace_hessian_matches_differences_and_a_missing_prior_term_is_caught():
    def gap(module):
        w, _, _, H = module["laplace"](X, Y) if isinstance(module, dict) else module.laplace(X, Y)
        f = lambda v: L.log_joint(v[0], v[1], X, Y)  # noqa: E731
        e = np.eye(2) * 1e-4
        num = -np.array([[(f(w + a + b) - f(w + a - b) - f(w - a + b) + f(w - a - b)) / 4e-8 for b in e] for a in e])
        return np.abs(H - num).max()
    assert gap(L) < 1e-5
    assert gap(mutant("s02_laplace", " + np.eye(2) / PRIOR_SD**2  #", "  #")) > 0.1


def test_laplace_mode_is_the_grid_argmax():
    w = L.laplace(X, Y)[0]
    lj = L.log_joint(L.W0, L.W1, X, Y)
    i = np.unravel_index(np.argmax(lj), lj.shape)
    assert abs(L.W0[i] - w[0]) < 0.025 and abs(L.W1[i] - w[1]) < 0.025


def test_metropolis_matches_the_grid_and_a_tempered_acceptance_is_caught():
    chain = MH.metropolis(X, Y, step=1.0, n=8000)[0][800:]
    assert np.abs(chain.mean(0) - MEAN).max() < 0.15 and np.abs(chain.std(0) / SD - 1).max() < 0.1
    bad = mutant("s03_metropolis", "< lq - lp:", "< (lq - lp) / 2:")["metropolis"](X, Y, step=1.0, n=8000)[0][800:]
    assert np.abs(bad.std(0) / SD - 1).max() > 0.2


def test_hastings_correction_restores_the_posterior():
    good = HA.drifting_chain(X, Y, correct=True, n=12000)
    bad = HA.drifting_chain(X, Y, correct=False, n=12000)
    assert abs(good[:, 1].mean() - MEAN[1]) < 0.15 and bad[:, 1].mean() - MEAN[1] > 0.5


def test_ess_on_known_chains_and_a_wrong_start_of_tau_is_caught():
    rng = np.random.default_rng(0)
    iid = rng.normal(size=20000)
    ar = np.empty(20000)
    ar[0] = 0.0
    for t in range(1, 20000):
        ar[t] = 0.9 * ar[t - 1] + rng.normal()
    assert abs(ESS.ess(iid) / 20000 - 1) < 0.1
    assert abs(ESS.ess(ar) / (20000 * 0.1 / 1.9) - 1) < 0.25
    bad = mutant("s05_ess", "tau = -1.0", "tau = 1.0")
    assert bad["ess"](iid) / 20000 < 0.5


def test_cavi_variances_are_one_minus_rho_squared_and_a_sign_error_is_caught():
    for rho in (0.3, 0.7, 0.95):
        m, var, _ = CA.cavi(rho)
        assert np.allclose(m, CA.MEAN, atol=1e-8) and np.allclose(var, 1 - rho**2, atol=1e-12)
    bad = mutant("s07_cavi", "(m[0] - MEAN[0])", "(m[0] + MEAN[0])")
    m, _, _ = bad["cavi"](0.7)
    assert np.abs(m - CA.MEAN).max() > 0.5


def test_bound_gap_equals_kl_on_the_grid_and_a_wrong_entropy_is_caught():
    def gap_minus_kl(module):
        fit = module["fit_vi"] if isinstance(module, dict) else module.fit_vi
        m, s, bound, _ = fit(X, Y)
        p = L.grid_truth(X, Y)[0]
        q = np.exp(-((L.W0 - m[0]) / s[0]) ** 2 / 2 - ((L.W1 - m[1]) / s[1]) ** 2 / 2) / (2 * np.pi * s[0] * s[1])
        q = q * L.CELL
        return LOG_EV - bound - (q * (np.log(q) - np.log(p))).sum()
    assert abs(gap_minus_kl(VI)) < 1e-3
    bad = mutant("s08_vi", "np.log(2 * np.pi * np.e * s0 * s1)", "np.log(2 * np.pi * s0 * s1)")
    assert abs(gap_minus_kl(bad)) > 0.1


def test_gaussian_predictive_agrees_with_sampling_and_unnormalised_weights_are_caught():
    mean, cov = np.array([0.5, 2.0]), np.array([[0.3, 0.1], [0.1, 0.8]])
    W = np.random.default_rng(1).multivariate_normal(mean, cov, 400000)
    for x_new in (0.0, -1.5):
        mc = (1 / (1 + np.exp(-(W @ [1.0, x_new])))).mean()
        assert abs(FAR.gaussian_predictive(mean, cov, x_new) - mc) < 2e-3
    bad = mutant("s08_vi", "WEIGHTS = WEIGHTS / WEIGHTS.sum()", "WEIGHTS = WEIGHTS")
    phi = np.array([1.0, -1.5])
    a = phi @ mean + np.sqrt(phi @ cov @ phi) * bad["NODES"]
    assert abs((1 / (1 + np.exp(-a))) @ bad["WEIGHTS"] - FAR.gaussian_predictive(mean, cov, -1.5)) > 0.01


def test_cavi_mixture_bound_never_falls_and_ends_at_a_local_maximum_and_a_wrong_variance_is_caught():
    x, held = MIX.make_data(1000, 0), MIX.make_data(200, 1)
    bounds = MIX.cavi(x, held, seed=0)[1]
    assert (np.diff(bounds) >= -1e-9).all()
    m, s2 = np.random.default_rng(0).normal(x.mean(), x.std(), MIX.K), np.ones(MIX.K)  # the step's start, seed 0
    for _ in range(300):  # Algorithm 2 again, keeping every variational parameter
        lp = x[:, None] * m - (m**2 + s2) / 2
        phi = np.exp(lp - MIX.logsumexp(lp, axis=1, keepdims=True))
        s2 = 1 / (1 / MIX.PRIOR_VAR + phi.sum(0))
        m = (phi * x[:, None]).sum(0) * s2
    base = MIX.elbo(x, phi, m, s2)
    assert abs(base - bounds[-1]) < 1e-6
    for k in range(MIX.K):
        for d in (-1e-3, 1e-3):
            assert MIX.elbo(x, phi, m + d * np.eye(MIX.K)[k], s2) <= base + 1e-9
            assert MIX.elbo(x, phi, m, s2 * (1 + d * np.eye(MIX.K)[k])) <= base + 1e-9
    bad = mutant("s13_cavi_mixture", "s2 = 1 / (1 / PRIOR_VAR + phi.sum(0))",
                 "s2 = 1 / (1 / PRIOR_VAR + 2 * phi.sum(0))")
    assert bad["cavi"](x, held, seed=0)[1][-1] < bounds[-1] - 0.3
