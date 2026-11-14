"""What ch. 4 relies on without a trained model: CI checks this. The recipe's shape and
keys, and the item response model on synthetic grades."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import KINDS, benchmark  # noqa: E402
from irt import fit_2pl, fit_theta, p_pass  # noqa: E402


def test_recipe_shape_and_keys():
    suite = benchmark(seed=1)
    assert len(suite.items) == 400 and len({it.id for it in suite.items}) == 400
    assert all(sum(it.meta["kind"] == k for it in suite.items) == 50 for k in KINDS)
    easy = benchmark(seed=4, hard=0.0, name="easy")
    assert not any(it.meta[k] for it in easy.items for k in ("new_words", "new_wording", "long"))
    assert all(it.meta["new_words"] for it in benchmark(seed=2, new_words=1.0, name="n").items)
    for it in suite.items:
        nums = [int(w) for w in it.prompt.replace("+", " ").replace("-", " ").rstrip("?").split()
                if w.isdigit()]
        if it.meta["kind"] == "add":
            assert int(it.target) == sum(nums)
        if it.meta["kind"] == "compare":
            assert int(it.target) == max(nums)
        if it.meta["kind"] == "subtract":
            assert int(it.target) == max(nums) - min(nums) >= 0
    assert benchmark(seed=1).fingerprint() == suite.fingerprint()  # a draw is reproducible


def test_irt_recovers_the_order_of_abilities():
    rng = np.random.default_rng(0)
    theta, a, b = np.linspace(-2, 2, 12), rng.uniform(0.7, 2.0, 300), rng.normal(0, 1.5, 300)
    X = (rng.random((12, 300)) < p_pass(theta, a, b)).astype(float)
    t, a_hat, b_hat = fit_2pl(X, steps=800)
    assert np.all(np.diff(t[np.argsort(theta)]) > -0.3)  # nearly monotone in the truth
    assert np.corrcoef(t, theta)[0, 1] > 0.97 and np.corrcoef(b_hat, b)[0, 1] > 0.8
    assert abs(fit_theta(X[-1], a, b) - theta[-1]) < 0.6
