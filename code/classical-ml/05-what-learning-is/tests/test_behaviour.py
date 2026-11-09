"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
import warnings
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


V = load("s06_validation")


def chosen_mean(chooser, datasets=60, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.mean([chooser(*V.sample(30, rng))[0] for _ in range(datasets)]))


def choose_on_training(x, y, degrees=range(0, 16)):
    """Mutant: the validation score replaced by the training score."""
    cut = len(x) * 2 // 3
    errors = []
    for degree in degrees:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = np.polyfit(x[:cut], y[:cut], degree)
        errors.append(V.mse(fit, x[:cut], y[:cut]))
    best = int(np.argmin(errors))
    return degrees[best], errors[best]


def test_validation_avoids_high_degrees_and_the_mutant_does_not():
    assert chosen_mean(V.choose_degree) < 7
    assert chosen_mean(choose_on_training) > 12


def test_degree_nine_interpolates_ten_points():
    rng = np.random.default_rng(0)
    x, y = V.sample(10, rng)
    assert V.mse(np.polyfit(x, y, 9), x, y) < 1e-15
    assert V.mse(np.polyfit(x, y, 3), x, y) > 1e-3


def test_chebyshev_interpolates_where_polyfit_does_not():
    from numpy.polynomial import chebyshev

    rng = np.random.default_rng(1)
    x, y = V.sample(30, rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        naive = V.mse(np.polyfit(x, y, 29), x, y)
    t = 2 * x - 1
    good = np.mean((chebyshev.chebval(t, chebyshev.chebfit(t, y, 29)) - y) ** 2)
    assert good < 1e-6
    assert naive > 1e-3


def test_lookup_memorises_and_the_mutant_does_not():
    L = load("s12_lookup")
    rng = np.random.default_rng(6)
    x, y = V.sample(30, rng)
    model = L.Lookup().fit(x, y)
    assert L.mse_of(model, x, y) == 0

    class NoMemory(L.Lookup):
        def predict(self, x):
            return np.full(len(x), self.default)

    assert L.mse_of(NoMemory().fit(x, y), x, y) > 0.1


def test_winner_is_inflated_and_scoring_on_fresh_data_is_not():
    N = load("s13_noise_labels")
    rng = np.random.default_rng(1)
    rows = np.array([N.run(rng, candidates=200, n=100, fresh=2000) for _ in range(12)])
    assert rows[:, 0].mean() > 0.6
    assert abs(rows[:, 1].mean() - 0.5) < 0.03


def test_sorted_split_chooses_lower_degrees():
    rng = np.random.default_rng(4)
    shuffled, ordered = [], []
    for _ in range(30):
        x, y = V.sample(30, rng)
        index = np.argsort(x)
        shuffled.append(V.choose_degree(x, y)[0])
        ordered.append(V.choose_degree(x[index], y[index])[0])
    assert np.median(ordered) < np.median(shuffled)
