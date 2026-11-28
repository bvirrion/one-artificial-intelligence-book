"""lab.roofline: the ridge, the roof at both ends, predictions and limits on both sides of the ridge, arrays, the
utilisation shares, and the refusals."""
import numpy as np
import pytest
from lab.roofline import Roof, intensity, utilisation


def test_ridge_and_roof():
    r = Roof(100e9, 20e9, "toy")
    assert r.ridge() == 5.0
    assert r.attainable(1.0) == 20e9 and r.attainable(5.0) == 100e9 and r.attainable(50.0) == 100e9
    assert np.allclose(r.attainable([0.5, 2, 10]), [10e9, 40e9, 100e9])
    assert str(r) == "toy: 100.0 GFLOP/s, 20.0 GB/s, ridge 5.00 FLOP/byte"


def test_predict_and_limit():
    r = Roof(100e9, 20e9)
    assert r.predict(1e9, 1e9) == 0.05 and r.limit(1e9, 1e9) == "memory"
    assert r.predict(1e11, 1e9) == 1.0 and r.limit(1e11, 1e9) == "compute"
    assert r.limit(5e9, 1e9) == "compute"  # at the ridge exactly
    assert np.allclose(r.predict([1e9, 1e11], [1e9, 1e9]), [0.05, 1.0])
    assert r.efficiency(1e9, 1e9, 0.1) == 0.5 and r.efficiency(1e9, 1e9, 0.025) == 2.0


def test_intensity_and_utilisation():
    assert intensity(8, 2) == 4.0 and intensity(1, 0) == np.inf
    assert np.allclose(intensity([2, 6], [1, 2]), [2, 3])
    assert utilisation(50e9, 1.0, 100e9) == 0.5
    assert isinstance(utilisation(1.0, 1.0, 2.0), float)


def test_refusals():
    with pytest.raises(ValueError):
        Roof(0, 1)
    with pytest.raises(ValueError):
        Roof(1, 1).predict(-1, 1)
    with pytest.raises(ValueError):
        intensity(1, -1)
    with pytest.raises(ValueError):
        utilisation(1, 0, 1)
    with pytest.raises(ValueError):
        Roof(1, 1).attainable(-0.5)
