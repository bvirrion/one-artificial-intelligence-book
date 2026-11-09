"""What the chapter claims, run from its steps, with mutants the checks must catch. Kept fast: no network."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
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
    space = {"__name__": "mutant", "__file__": str(STEPS / f"{step}.py")}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space


def test_split_and_stratified_draw():
    s = load("s01_curve")
    (Xp, yp), (Xt, yt) = s.digits()
    assert len(yp) == 1500 and len(yt) == 297 and Xp.max() <= 1
    lab = s.stratified(yp, 2, 0)
    assert np.all(np.bincount(yp[lab], minlength=10) == 2)


def test_self_training_never_reads_true_labels_of_the_pool():
    s = load("s02_self_training")
    (Xp, yp), (Xt, yt) = load("s01_curve").digits()
    lab = load("s01_curve").stratified(yp, 2, 0)
    scrambled = yp.copy()
    rest = np.setdiff1d(np.arange(len(yp)), lab)
    scrambled[rest] = np.random.default_rng(0).permutation(scrambled[rest])
    a = s.self_train(Xp, yp, lab, 0.7, rounds=2, Xt=Xt, yt=yt)[1]
    b = s.self_train(Xp, scrambled, lab, 0.7, rounds=2, Xt=Xt, yt=yt)[1]
    assert [r[2] for r in a] == [r[2] for r in b]  # same test accuracy whatever the hidden labels
    m = mutant("s02_self_training", "np.r_[yp[lab], guess[keep]]", "np.r_[yp[lab], yp[unl][keep]]")
    c = m["self_train"](Xp, scrambled, lab, 0.7, rounds=2, Xt=Xt, yt=yt)[1]
    assert [r[2] for r in a] != [r[2] for r in c]


def test_harmonic_propagation_is_an_average_of_neighbours():
    s = load("s04_assumption")
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 0.3, (40, 2)), rng.normal(3, 0.3, (40, 2))]
    out = s.propagate(X, np.array([0, 40]), np.array([0, 1]))
    assert np.all(out[:40] == 0) and np.all(out[40:] == 1)
    m = mutant("s04_assumption", "out[lab], out[unl] = y_lab, f > 0.5", "out[lab], out[unl] = y_lab, f < 0.5")
    assert np.all(m["propagate"](X, np.array([0, 40]), np.array([0, 1]))[1:40] == 1)


def test_scores():
    s8, s9 = load("s08_active"), load("s09_strategies")

    class Fixed:
        def predict_proba(self, X):
            return np.array([[0.5, 0.3, 0.2], [0.45, 0.45, 0.1], [0.9, 0.05, 0.05]])
    X = np.zeros((3, 1))
    assert np.argmax(s8.least_confident(Fixed(), X, None, None, None)) == 1
    assert np.argmax(s9.margin(Fixed(), X, None, None, None)) == 1
    assert np.argmax(s9.entropy(Fixed(), X, None, None, None)) == 0
    m = mutant("s09_strategies", "return -(p[:, -1] - p[:, -2])", "return p[:, -1] - p[:, -2]")
    assert np.argmax(m["margin"](Fixed(), X, None, None, None)) == 2


def test_active_loop_counts_and_stops():
    s = load("s08_active")
    (Xp, yp), (Xt, yt) = load("s01_curve").digits()
    curve, rows = s.run(Xp, yp, Xt, yt, s.random_order, 0, budget=30)
    assert [n for n, _ in curve] == [10, 15, 20, 25, 30] and len(set(rows)) == 30
    curve, _ = s.run(Xp, yp, Xt, yt, s.random_order, 0, budget=400, stop=0.5)
    assert curve[-1][1] >= 0.5 and all(a < 0.5 for _, a in curve[:-1])


def test_batch_diversity_skips_copies():
    s = load("s10_batch")
    (Xp, yp), _ = load("s01_curve").digits()
    X, y = np.repeat(Xp[:300], 10, 0), np.repeat(yp[:300], 10)
    model = load("s01_curve").fit(X[::10][:50], y[::10][:50])
    rng = np.random.default_rng(0)
    cand = np.arange(len(y))
    assert len(set(np.array(s.pick("top k", model, X, cand, rng)) // 10)) == 2
    assert len(set(np.array(s.pick("diverse", model, X, cand, rng)) // 10)) == 20
    m = mutant("s10_batch", "> radius**2", ">= 0")
    assert len(set(np.array(m["pick"]("diverse", model, X, cand, rng)) // 10)) == 2
