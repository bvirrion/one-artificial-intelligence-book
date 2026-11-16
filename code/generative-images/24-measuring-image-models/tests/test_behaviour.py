"""The chapter's measurements on known cases, with no trained network: the Frechet distance,
the 1/N fit, the stand-in models' construction and the power of the binomial test."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from lab.genmetrics import frechet_distance  # noqa: E402
from s01_two_models import HELD, HELD_Y, TRAIN, model_b  # noqa: E402
from s02_frechet import frechet  # noqa: E402
from s04_extrapolate import extrapolate  # noqa: E402
from s06_copies import copier  # noqa: E402
from s09_is import one_per_class  # noqa: E402
from s10_2afc import power  # noqa: E402


def test_frechet_matches_closed_form_and_library():
    d = 5
    eye = torch.eye(d, dtype=torch.float64)
    m = torch.full((d,), 1.0, dtype=torch.float64)
    assert abs(frechet(0 * m, eye, m, 4 * eye) - (d + d * 1.0)) < 1e-9
    g = torch.Generator().manual_seed(1)
    a = torch.randn(d, d, generator=g, dtype=torch.float64)
    c = a @ a.T + eye
    assert abs(frechet(m, c, -m, eye) - frechet_distance(m, c, -m, eye)) < 1e-8
    assert abs(frechet(m, c, m, c)) < 1e-9


def test_the_fit_recovers_a_plus_b_over_n():
    rows = [(n, 40.0 + 4500.0 / n, 0.0) for n in (250, 500, 1000, 5000)]
    infinite, slope = extrapolate(rows)
    assert abs(infinite - 40.0) < 1e-9 and abs(slope - 4500.0) < 1e-6


def test_the_stand_ins_are_built_as_described():
    assert len(TRAIN) == 50_000 and len(HELD) == 10_000
    assert torch.equal(copier(7), TRAIN[:7])
    blurred = model_b(64)
    assert blurred.shape == (64, 1, 28, 28) and abs(float(blurred.mean() - HELD.mean())) < 0.05
    picks = one_per_class(20)
    assert torch.equal(picks[:10], picks[10:])
    labels = [int(HELD_Y[(HELD == p).flatten(1).all(1)][0]) for p in picks[:10]]
    assert labels == list(range(10))


def test_power_grows_with_trials_and_is_alpha_with_no_preference():
    assert power(0.5, 200) <= 0.05
    values = [power(0.446, n) for n in (50, 200, 800)]
    assert values == sorted(values) and values[-1] > 0.8
