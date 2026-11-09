"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


PC = load("s01_pca")
RE = load("s03_reconstruct")
TS = load("s07_tsne")
X, Y = load_digits(return_X_y=True)


def mutant(step, old, new, name):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space[name]


def test_pca_matches_library_up_to_sign_and_uncentred_mutant_does_not():
    mean, S, Vt = PC.pca(X)
    lib = PCA(5).fit(X)
    assert np.allclose(np.abs((Vt[:5] * lib.components_).sum(1)), 1, atol=1e-8)
    assert np.allclose(S[:5] ** 2 / (len(X) - 1), lib.explained_variance_)
    wrong = mutant("s01_pca", "mean = X.mean(0)", "mean = 0 * X.mean(0)", "pca")
    assert abs(wrong(X)[2][0] @ lib.components_[0]) < 0.1


def test_reconstruction_error_is_the_discarded_spectrum_and_a_shuffled_basis_breaks_it():
    mean, S, Vt = PC.pca(X)
    for k in (3, 17):
        error = ((X - RE.reconstruct(X, mean, Vt, k)) ** 2).sum()
        assert abs(error - (S[k:] ** 2).sum()) < 1e-6 * error
    shuffled = Vt[::-1].copy()
    assert ((X - RE.reconstruct(X, mean, shuffled, 3)) ** 2).sum() > 1.3 * (S[3:] ** 2).sum()


def test_affinities_reach_the_perplexity_and_sum_to_one():
    P = TS.affinities(X[:120], perplexity=10.0)
    assert abs(P.sum() - 1) < 1e-9 and np.allclose(P, P.T)
    wider = TS.affinities(X[:120], perplexity=40.0)
    assert (P > 1e-4).sum() < (wider > 1e-4).sum()  # a larger perplexity spreads the probability over more pairs


def test_gradient_is_right_and_a_sign_mutant_fails_to_learn():
    Xs = X[:150]
    Yemb, cost = TS.tsne(Xs, perplexity=10, iters=400)
    assert trustworthiness(Xs, Yemb, n_neighbors=5) > 0.9
    wrong = mutant("s07_tsne", "velocity = momentum * velocity - rate * grad",
                   "velocity = momentum * velocity + rate * grad * 1e-3", "tsne")
    Ybad, bad_cost = wrong(Xs, perplexity=10, iters=400)
    assert trustworthiness(Xs, Ybad, n_neighbors=5) < 0.7 and bad_cost > cost


def test_kl_is_zero_when_q_equals_p():
    rng = np.random.default_rng(0)
    Yemb = rng.normal(size=(6, 2))
    _, Q, _ = TS.kl(np.full((6, 6), 1 / 30) * (1 - np.eye(6)), Yemb)
    assert abs(TS.kl(Q, Yemb)[0]) < 1e-12
