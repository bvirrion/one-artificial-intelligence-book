"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal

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


S05 = load("s05_noise")
X, Y = S05.sample()


def interpolates(condition):
    mean, cov = condition(X, Y, X, S05.rbf)
    return np.allclose(mean, Y, atol=1e-4) and np.all(np.abs(np.diag(cov)) < 1e-4)


def test_exact_conditioning_passes_through_the_data_with_no_uncertainty_and_a_sign_slip_is_caught():
    assert interpolates(S05.condition)
    bad = mutant("s05_noise", "kernel(x_new, x_new) - V.T @ V", "kernel(x_new, x_new) + V.T @ V")
    assert not interpolates(bad["condition"])


def noisy_matches_formula(condition):
    at = np.linspace(0, 12, 9)
    mean, cov = condition(X, Y, at, S05.rbf, noise=0.3)
    C = S05.rbf(X, X) + 0.09 * np.eye(len(X))
    K_s = S05.rbf(X, at)
    return np.allclose(mean, K_s.T @ np.linalg.solve(C, Y), atol=1e-8) and np.allclose(
        cov, S05.rbf(at, at) - K_s.T @ np.linalg.solve(C, K_s), atol=1e-8)


def test_noisy_conditioning_is_the_textbook_formula_with_the_noise_variance_and_a_noise_sd_is_caught():
    assert noisy_matches_formula(S05.condition)
    bad = mutant("s05_noise", "(noise**2 + jitter)", "(noise + jitter)")
    assert not noisy_matches_formula(bad["condition"])


def test_far_from_the_data_the_prediction_returns_to_the_prior():
    mean, cov = S05.condition(X, Y, np.array([40.0]), S05.rbf, noise=0.3)
    assert abs(mean[0]) < 1e-6 and abs(cov[0, 0] - 1) < 1e-6


def draws_have_covariance(draw):
    x = np.linspace(0, 5, 6)
    K = S05.rbf(x, x) + 1e-8 * np.eye(6)
    f = draw(K, 40000)
    return np.abs(np.cov(f) - K).max() < 0.03


def test_draws_have_the_kernel_as_covariance_and_a_transposed_factor_is_caught():
    assert draws_have_covariance(S05.draw)
    bad = mutant("s05_noise", "return L @ np.random", "return L.T @ np.random")
    assert not draws_have_covariance(bad["draw"])


def linear_matches_weights(linear):
    rng = np.random.default_rng(4)
    x, y, at = rng.uniform(0, 4, 6), rng.normal(size=6), np.array([-1.0, 10.0])
    mean, cov = S05.condition(x, y, at, linear, noise=0.5, jitter=0.0)
    Phi, P = np.column_stack([np.ones(6), x]), np.column_stack([np.ones(2), at])
    Sw = np.linalg.inv(np.eye(2) + Phi.T @ Phi / 0.25)
    return np.allclose(mean, P @ Sw @ Phi.T @ y / 0.25) and np.allclose(cov, P @ Sw @ P.T)


def test_the_linear_kernel_is_bayesian_linear_regression_and_a_missing_intercept_is_caught():
    assert linear_matches_weights(load("s06_linear").linear)
    bad = mutant("s06_linear", "(1 + np.multiply.outer(a, b))", "np.multiply.outer(a, b)")
    assert not linear_matches_weights(bad["linear"])


def evidence_is_gaussian_logpdf(log_evidence):
    x, y = X[:7], Y[:7]
    C = S05.rbf(x, x, 1.3) + (0.2**2 + 1e-10) * np.eye(7)
    return abs(log_evidence(x, y, 1.3, 0.2) - multivariate_normal(np.zeros(7), C).logpdf(y)) < 1e-9


def test_log_evidence_is_the_gaussian_density_and_a_doubled_determinant_is_caught():
    assert evidence_is_gaussian_logpdf(load("s08_evidence").log_evidence)
    bad = mutant("s08_evidence", "- np.log(np.diag(L)).sum()", "- 2 * np.log(np.diag(L)).sum()")
    assert not evidence_is_gaussian_logpdf(bad["log_evidence"])


def periodic_is_right(periodic):
    a = np.array([0.3])
    same = periodic(a, a + 2.5)[0, 0]
    half = periodic(a, a + 1.25)[0, 0]
    return abs(same - 1) < 1e-12 and abs(half - np.exp(-2)) < 1e-12


def test_the_periodic_kernel_repeats_each_period_and_is_least_alike_half_way_and_a_doubled_frequency_is_caught():
    S09 = load("s09_kernels")
    assert periodic_is_right(S09.periodic)
    r = np.linspace(0, 3, 7)
    assert np.allclose(S09.matern32(np.zeros(1), r)[0], (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r))
    bad = mutant("s09_kernels", "np.sin(np.pi * np.subtract", "np.sin(2 * np.pi * np.subtract")
    assert not periodic_is_right(bad["periodic"])


def forecast_far_sd(forecast):
    t = np.linspace(0, 5, 30)
    kernel = lambda a, b, scale, length: S05.rbf(a, b, length, scale)  # noqa: E731
    _, sd = forecast(kernel, (2.0, 0.5, 0.3), t, np.sin(t), np.array([500.0]))
    return sd[0]


def test_the_record_forecast_includes_the_noise_and_dropping_it_is_caught():
    assert abs(forecast_far_sd(load("s10_record").forecast) - np.hypot(2.0, 0.3)) < 1e-6
    bad = mutant("s10_record", "- (V**2).sum(0) + noise**2", "- (V**2).sum(0)")
    assert abs(forecast_far_sd(bad["forecast"]) - np.hypot(2.0, 0.3)) > 0.01


def quadratic_rank(quadratic):
    t = np.linspace(1960, 2010, 40)
    return np.linalg.matrix_rank(quadratic(t, t, 1.0, 20.0), tol=1e-8)


def test_the_quadratic_kernel_has_three_features_and_a_linear_one_is_caught():
    assert quadratic_rank(load("s12_quadratic").quadratic) == 3
    bad = mutant("s12_quadratic", "/ length**2) ** 2", "/ length**2) ** 1")
    assert quadratic_rank(bad["quadratic"]) == 2


def inducing_at_the_data_is_exact(module):
    x, y = module["make"](60) if isinstance(module, dict) else module.make(60)
    inducing = module["inducing"] if isinstance(module, dict) else module.inducing
    exact = module["exact"] if isinstance(module, dict) else module.exact
    at = np.linspace(0, 50, 30)
    return np.abs(inducing(x, y, x, at) - exact(x, y, at)).max() < 1e-4


def test_inducing_points_at_every_input_give_the_exact_mean_and_a_missing_noise_term_is_caught():
    assert inducing_at_the_data_is_exact(load("s15_inducing"))
    bad = mutant("s15_inducing", "NOISE**2 * rbf(z, z) + K_mn", "rbf(z, z) + K_mn")
    assert not inducing_at_the_data_is_exact(bad)
