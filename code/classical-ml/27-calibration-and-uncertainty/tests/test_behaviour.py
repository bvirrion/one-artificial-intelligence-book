"""What the chapter claims, run from its steps, with mutants the checks must catch. No network is trained here."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
sys.path.insert(0, str(STEPS))


def load(step, folder=STEPS):
    spec = importlib.util.spec_from_file_location(step, folder / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def mutant(step, old, new, folder=STEPS):
    source = (folder / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space


S04 = load("s04_temperature")
RNG = np.random.default_rng(0)


def ece_is_right(ece):
    conf = np.r_[np.full(100, 0.7), np.full(300, 0.95)]
    correct = np.r_[np.arange(100) < 70, np.arange(300) < 240]  # accuracy 0.7 and 0.8
    return abs(ece(conf, correct) - 0.75 * 0.15) < 1e-12


def test_ece_weights_each_bins_gap_by_its_share_and_counting_rows_instead_is_caught():
    assert ece_is_right(S04.ece)
    bad = mutant("s04_temperature", "sum(n / len(conf) * abs", "sum(n * abs")
    assert not ece_is_right(bad["ece"])


def every_row_binned(reliability):
    conf = np.r_[RNG.uniform(0.5, 1, 99), 1.0]
    return sum(n for _, _, n, _, _ in reliability(conf, np.ones(100, bool))) == 100


def test_a_confidence_of_exactly_one_lands_in_the_top_bin_and_dropping_the_clamp_is_caught():
    assert every_row_binned(S04.reliability)
    bad = mutant("s04_temperature", "np.minimum((conf * bins).astype(int), bins - 1)", "(conf * bins).astype(int)")
    assert not every_row_binned(bad["reliability"])


def nll_matches(nll):
    z = RNG.normal(size=(50, 3))
    y = RNG.integers(0, 3, 50)
    return abs(nll(z, y, 2.0) - log_loss(y, S04.softmax(z / 2.0), labels=[0, 1, 2])) < 1e-10


def test_nll_is_scikit_learns_log_loss_and_reading_the_wrong_column_is_caught():
    assert nll_matches(S04.nll)
    bad = mutant("s04_temperature", "s[np.arange(len(y)), y]", "s[:, 1]")
    assert not nll_matches(bad["nll"])


def recovered_temperature(fit_temperature):
    z_true = RNG.normal(0, 2, size=(20000, 2))
    y = (RNG.random(20000) < S04.softmax(z_true)[:, 1]).astype(int)
    return fit_temperature(3.0 * z_true, y)


def test_the_temperature_of_logits_three_times_too_large_is_three_and_multiplying_is_caught():
    assert abs(recovered_temperature(S04.fit_temperature) - 3.0) < 0.15
    bad = mutant("s04_temperature", "    s = z / T\n", "    s = z * T\n")
    assert abs(recovered_temperature(bad["fit_temperature"]) - 3.0) > 1.0


def test_a_temperature_never_changes_a_prediction():
    z = RNG.normal(size=(1000, 4))
    for T in (0.1, 0.7, 5.35, 40.0):
        assert np.array_equal(S04.softmax(z).argmax(1), S04.softmax(z / T).argmax(1))


def scores_match(scores):
    p, y = RNG.uniform(0.05, 0.95, 400), RNG.integers(0, 2, 400)
    return abs(scores(p, y)[1] - log_loss(y, p)) < 1e-10


def test_platt_scoring_reads_p_good_as_the_positive_class_and_swapping_is_caught():
    S06 = load("s06_platt_isotonic")
    assert scores_match(S06.scores)
    bad = mutant("s06_platt_isotonic", "np.c_[1 - p_good, p_good]", "np.c_[p_good, 1 - p_good]")
    assert not scores_match(bad["scores"])


class Fixed(torch.nn.Module):
    """A stand-in network that gives every row the same two logits."""

    def __init__(self, logits):
        super().__init__()
        self.z = torch.tensor(logits, dtype=torch.float32)

    def forward(self, x):
        return self.z.expand(len(x), 2)


def averaged(average):
    models = [Fixed([0.0, np.log(9.0)]), Fixed([np.log(9.0), 0.0])]  # p(good) 0.9 and 0.1
    return average(models, np.zeros((3, 11)))[0, 1]


def test_the_ensemble_averages_probabilities_and_a_max_is_caught():
    assert abs(averaged(load("s07_ensemble").average) - 0.5) < 1e-6
    bad = mutant("s07_ensemble", "return np.mean([softmax", "return np.max([softmax")
    assert abs(averaged(bad["average"]) - 0.5) > 0.3


def murphy_exact(decompose):
    f = np.repeat([0.12, 0.37, 0.62, 0.88], 250)  # constant inside each bin: the split is exact
    y = (RNG.random(1000) < np.repeat([0.2, 0.3, 0.7, 0.8], 250)).astype(float)
    rel, res, unc = decompose(f, y)
    return abs(np.mean((f - y) ** 2) - (rel - res + unc)) < 1e-12


def test_murphys_split_is_exact_for_forecasts_constant_in_each_bin_and_a_wrong_resolution_is_caught():
    S09 = load("s09_brier")
    assert murphy_exact(S09.decompose)
    bad = mutant("s09_brier", "res += share * (o - base) ** 2", "res += share * (f - base) ** 2")
    assert not murphy_exact(bad["decompose"])


def share_good(table):
    return table()[1].mean()


def test_the_table_has_about_a_third_good_wines_and_a_moved_cut_is_caught():
    S01 = load("s01_overconfident")
    X, y = S01.table()
    assert X.shape == (6000, 11) and not np.isnan(X).any() and 0.35 < y.mean() < 0.38
    bad = mutant("s01_overconfident", "(grade >= 6)", "(grade >= 7)")
    assert share_good(bad["table"]) < 0.2


def test_the_conformal_threshold_is_the_901st_smallest_of_1000_and_an_n_instead_of_n_plus_1_is_caught():
    EX = HERE / "exercises"
    sys.path.insert(0, str(EX))
    scores = RNG.permutation(1000) / 1000.0
    assert load("weekend", EX).conformal_threshold(scores) == 0.900
    bad = mutant("weekend", "int(np.ceil((n + 1) * (1 - alpha)))", "int(np.ceil(n * (1 - alpha)))", EX)
    assert bad["conformal_threshold"](scores) == 0.899
