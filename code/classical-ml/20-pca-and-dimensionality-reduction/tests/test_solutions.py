"""Every numerical answer in the solutions file, recomputed."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EX = HERE / "exercises"
sys.path.insert(0, str(EX))
sys.path.insert(0, str(HERE / "steps"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def test_pca_by_hand():
    C, values, first, share = load("pca_by_hand").main()
    assert C == [[6.6667, 2.6667], [2.6667, 1.3333]] and values == [7.7712, 0.2288]
    assert first == [0.9239, 0.3827] and share == 0.9714


def test_leak_check():
    assert load("leak_check").main() == (0.9732, 0.9732)


def test_components_for_share():
    assert load("components_for_share").main() == ({0.9: 21, 0.95: 29, 0.99: 41}, 3)


def test_wine_knn():
    assert load("wine_knn").main() == (0.691, 0.966, 0.554)


def test_perplexity_neighbours():
    assert load("perplexity_neighbours").main() == {5: (3.82, 6, 5.0), 30: (5.98, 36, 30.0), 100: (8.93, 94, 100.0)}


def test_no_exaggeration():
    assert load("no_exaggeration").main() == {True: (0.3555, 0.987), False: (0.3085, 0.987)}


def test_gradient_check():
    worst, scale = load("gradient_check").main()
    assert worst < 1e-8 and scale == 0.1107


def test_trust_by_hand():
    assert load("trust_by_hand").main() == (0.830006, 0.830003)


@pytest.mark.reference
def test_map_that_lies():
    m = load("map_that_lies")
    out = m.main()
    assert out["true"][1] == 4.88 and out["true"][0][3] == 100.9
    assert out["PCA"] == (1.0, 5.48, 0.1) and out["t-SNE"] == (0.503, 1.0, 0.564) and out["UMAP"] == (-0.395, 0.99, 1.641)
    assert m.wider() == {"t-SNE, perplexity 150": (0.859, 0.99, 0.197), "UMAP, 150 neighbours": (-0.528, 0.97, 1.988)}


def test_map_that_lies_pca_only():
    """The fast part of the named result: PCA keeps the line of centres, and the truth is as printed."""
    m = load("map_that_lies")
    X, labels, _ = m.groups()
    true, ratio = m.summary(X, labels)
    drawn, pca_ratio = m.summary(m.run("PCA", X), labels)
    assert round(float(ratio), 2) == 4.88 and abs(pca_ratio / ratio - 1) < 0.15
    import numpy as np
    assert np.corrcoef(true, drawn)[0, 1] > 0.99
