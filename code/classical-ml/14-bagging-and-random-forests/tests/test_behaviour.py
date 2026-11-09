"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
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


T = load("s01_one_tree")
B = load("s03_bagging")
R = load("s04_correlated")
OOB = load("s06_oob")
G = load("s07_grouped_oob")
P = load("s09_permutation")
S = load("s14_strength")


def small():
    Xa, Xb, ya, yb = T.table()
    return Xa[:400], Xb[:400], ya[:400], yb[:400]


def test_bootstrap_draws_with_replacement_and_full_size():
    Xa, _, ya, _ = small()
    _, drawn = B.bag(Xa, ya, 5, max_depth=2)
    assert all(len(rows) == len(ya) for rows in drawn)
    assert all(len(np.unique(rows)) < len(ya) for rows in drawn)


def test_committee_matches_formula():
    for rho, members in ((0.0, 10), (0.5, 20)):
        assert abs(R.committee(rho, members) - (rho + (1 - rho) / members)) < 0.02


def test_oob_uses_only_left_out_trees():
    Xa, _, ya, _ = small()
    fitted, drawn = B.bag(Xa, ya, 30)
    honest, _ = OOB.oob_score(fitted, drawn, Xa, ya)
    everyone = np.mean((B.vote(fitted, Xa) > 0.5) == ya)  # the mutant: every tree votes on every row
    assert everyone > 0.95 and honest < everyone - 0.05


def test_mutant_oob_with_in_bag_mask_is_caught():
    Xa, _, ya, _ = small()
    fitted, drawn = B.bag(Xa, ya, 30)
    source = (STEPS / "s06_oob.py").read_text(encoding="utf8").split('\n\nif __name__')[0]
    mutant = source.replace("out[rows] = False", "out[:] = True")
    space = {}
    exec(compile(mutant, "mutant", "exec"), space)
    assert space["oob_score"](fitted, drawn, Xa, ya)[0] > OOB.oob_score(fitted, drawn, Xa, ya)[0] + 0.05


def test_grouped_table_hides_batches_from_random_rows():
    X, y, group = G.sensors(10)
    assert X.shape == (500, 8) and len(np.unique(group)) == 10
    rates = [y[group == g].mean() for g in range(10)]
    assert max(rates) - min(rates) > 0.4


def test_permutation_of_an_unused_column_costs_nothing():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] > 0).astype(int)
    from sklearn.tree import DecisionTreeClassifier
    tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
    mean, _ = P.permuted_drop(tree, X, y, repeats=3)
    assert mean[1] == 0 and mean[0] > 0.3


def test_strength_and_correlation_of_identical_trees():
    Xa, Xb, ya, yb = small()
    fitted, _ = B.bag(Xa, ya, 3, max_depth=2)
    s, rho = S.strength_and_correlation([fitted[0]] * 3, Xb, yb)
    assert abs(rho - 1) < 1e-9 and abs(s - (2 * fitted[0].score(Xb, yb) - 1)) < 1e-9
