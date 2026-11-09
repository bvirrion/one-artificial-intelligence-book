"""What the chapter claims, within tolerances, on small runs: this is what CI checks."""
import numpy as np
import pytest


def preprocess_view(batch):
    out = batch[:]
    out /= 255.0
    return out


def preprocess_copy(batch):
    return batch / 255.0


def assert_leaves_input_alone(f):
    x = np.arange(12.0).reshape(3, 4)
    before = x.copy()
    f(x)
    assert np.array_equal(x, before)


def test_the_fixed_preprocess_leaves_its_input_alone():
    assert_leaves_input_alone(preprocess_copy)


def test_mutant_the_view_preprocess_fails_that_check():
    with pytest.raises(AssertionError):
        assert_leaves_input_alone(preprocess_view)


def train(preprocess, seed=0, epochs=6):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 256, size=(1024, 16)).astype(np.float64)
    true_w = rng.normal(size=16)
    y = (X / 255.0) @ true_w
    w = np.zeros(16)
    steps = []
    for _ in range(epochs):
        before = w.copy()
        for start in range(0, len(X), 32):
            xb, yb = preprocess(X[start : start + 32]), y[start : start + 32]
            w -= 0.2 * 2 * xb.T @ (xb @ w - yb) / len(xb)
        steps.append(float(np.linalg.norm(w - before)))
    fresh = rng.integers(0, 256, size=(256, 16)) / 255.0
    return float(((fresh @ w - fresh @ true_w) ** 2).mean()), steps, float(X.max())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_view_bug_stops_the_weights_at_each_seed(seed):
    good, _, good_max = train(preprocess_copy, seed)
    bad, steps, bad_max = train(preprocess_view, seed)
    assert good < 0.01 < bad
    assert good_max == 255 and bad_max < 1e-10
    assert steps[3] < 1e-3 * steps[0], "the weights stop moving"


def by_expansion(x):
    sq = (x**2).sum(axis=1)
    return sq[:, None] + sq[None, :] - 2 * x @ x.T


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_expansion_rounds_below_zero_on_the_diagonal_at_each_seed(seed):
    x = np.random.default_rng(seed).normal(size=(300, 64))
    d2 = by_expansion(x)
    assert d2.min() < 0
    off = d2.copy()
    np.fill_diagonal(off, 1.0)
    assert off.min() > 0, "with no repeated point, only the diagonal goes below zero"
    assert np.allclose(d2, ((x[:, None] - x[None, :]) ** 2).sum(axis=-1), atol=1e-9)


def fit(x, target, steps=400, lr=0.05):
    w, b = 0.0, 0.0
    for _ in range(steps):
        err = (w * x + b) - target
        w -= lr * 2 * (err * x).mean()
        b -= lr * 2 * err.mean()
    return w, b, float((err**2).mean())


@pytest.mark.parametrize("loc", [0.0, 1.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_broadcast_bug_trains_to_the_mean_at_two_data_sets(seed, loc):
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=loc, size=(200, 1))
    y = 3.0 * x[:, 0] + 1.0 + 0.1 * rng.normal(size=200)
    w, b, loss = fit(x, y, steps=2000)
    assert abs(w) < 1e-3 and abs(b - y.mean()) < 1e-3 and abs(loss - y.var()) < 1e-3
    w, b, loss = fit(x, y[:, None], steps=2000)
    assert abs(w - 3) < 0.1 and loss < 0.02


def by_hand(y, base, *index):
    """Read an element with the stride rule: byte offset = start + sum of index times stride."""
    start = y.ctypes.data - base.ctypes.data
    offset = start + sum(i * s for i, s in zip(index, y.strides, strict=True))
    return base.flat[offset // base.itemsize]


def test_stride_rule_and_figure_values():
    a = np.arange(12).reshape(3, 4)
    assert a[1, 2] == 6 == by_hand(a, a, 1, 2) and a.T[3, 1] == 7 == by_hand(a.T, a, 3, 1)
    assert a[:, ::-1][1, 0] == 7 == by_hand(a[:, ::-1], a, 1, 0)
    assert a.strides == (32, 8) and a.T.strides == (8, 32)
    f = a.copy(order="F")
    assert f.strides == (8, 24)
    assert f.ravel(order="K").tolist() == [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
    assert a[1:].ctypes.data - a.ctypes.data == 32
    assert a[1:].strides == (32, 8) and a[1:].shape == (2, 4)
    assert not np.shares_memory(a, a[[1, 2]]) and a[[1, 2]].ravel().tolist() == list(range(4, 12))


def minibatches(n, batch_size, rng):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


def minibatches_with_replacement(n, batch_size, rng):
    for start in range(0, n, batch_size):
        yield rng.integers(0, n, size=min(batch_size, n - start))


def assert_covers_each_index_once(gen):
    seen = np.concatenate(list(gen))
    assert sorted(seen.tolist()) == list(range(len(seen)))


def test_minibatches_cover_once_and_repeat_by_seed():
    assert_covers_each_index_once(minibatches(101, 7, np.random.default_rng(0)))
    a = [i.tolist() for i in minibatches(50, 7, np.random.default_rng(3))]
    b = [i.tolist() for i in minibatches(50, 7, np.random.default_rng(3))]
    assert a == b


def test_mutant_with_replacement_fails_the_cover_check():
    with pytest.raises(AssertionError):
        assert_covers_each_index_once(minibatches_with_replacement(101, 7, np.random.default_rng(0)))


def test_memory_error_shape_is_computed_without_allocating():
    assert np.broadcast_shapes((10**6, 1), (10**6,)) == (10**6, 10**6)
    assert round(8 * 10**12 / 2**40, 2) == 7.28
