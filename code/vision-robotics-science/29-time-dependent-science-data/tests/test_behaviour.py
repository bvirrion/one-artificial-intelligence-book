"""The generators and models of chapter 29, without long training: schedules, the
Lomb-Scargle periodogram against SciPy's, the window, value-dependent gaps and the network
inputs, the integrator's accuracy, and the flux model's exact conservation."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lombscargle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import odes  # noqa: E402
import signals  # noqa: E402
import stars  # noqa: E402


def test_schedule_is_nightly_and_seasonal():
    t = stars.schedule(np.random.default_rng(0))
    assert len(t) == 80 and (np.diff(t) > 0).all() and 59 < t.min() and t.max() < 301
    assert np.abs(t % 1 - 0.1).max() < 0.25


def test_lomb_scargle_agrees_with_scipy_and_finds_a_clean_period():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 50, 60))
    y = np.sin(2 * np.pi * t / 3.7)
    freqs = np.linspace(0.05, 1.0, 400)
    ours = stars.lomb_scargle(t, y, freqs)
    theirs = lombscargle(t, y - y.mean(), 2 * np.pi * freqs, normalize=True)
    assert np.allclose(ours, 2 * theirs, atol=1e-6) or np.allclose(ours, theirs, atol=1e-6)
    assert abs(1 / freqs[np.argmax(ours)] - 3.7) < 0.1
    assert stars.peaks(freqs, ours, 1) == [int(np.argmax(ours))]


def test_window_peaks_at_one_per_day_for_nightly_times():
    t = stars.schedule(np.random.default_rng(2))
    f = np.array([0.37, 1.0])
    w = np.abs(np.exp(2j * np.pi * np.outer(f, t)).sum(1)) ** 2 / len(t) ** 2
    assert w[1] > 0.8 and w[0] < 0.2


def test_sensor_fails_when_hot_and_episodes_hide_more_when_positive():
    true, obs = signals.sensor(np.random.default_rng(3), 3000)
    gone = np.isnan(obs)
    assert gone[true > 22].mean() > 0.5 > gone[true < 18].mean()
    level, seen, label = signals.episodes(np.random.default_rng(4), 500)
    assert np.isnan(seen[label == 1]).mean() > np.isnan(seen[label == 0]).mean()
    assert not np.isnan(seen[:, 0]).any()


def test_inputs_fill_forward_and_count_hours():
    obs = np.array([[1.0, np.nan, np.nan, 4.0]])
    x = signals.inputs(obs, "indicator")
    assert x[0, :, 0].tolist() == [1.0, 1.0, 1.0, 4.0]
    assert x[0, :, 1].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert np.allclose(x[0, :, 2], [0, 0.1, 0.2, 0])
    assert signals.inputs(obs, "mean")[0, 1, 0] == 2.5


def test_rk4_is_accurate_on_the_oscillator():
    times = torch.tensor([0.0, 0.7, 3.0, 6.2])
    z = odes.integrate(odes.oscillator, torch.tensor([1.0, 0.0]), times, 0.05)
    w = (1 - 0.05 ** 2) ** 0.5
    exact = np.exp(-0.05 * times.numpy()) * (np.cos(w * times.numpy())
                                            + 0.05 / w * np.sin(w * times.numpy()))
    assert np.allclose(z[:, 0].numpy(), exact, atol=1e-4)


def test_flux_conserves_mass_for_any_parameters():
    torch.manual_seed(0)
    m = odes.Flux()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_()
        z = odes.integrate(m, torch.tensor([[0.2, 3.0], [2.0, 0.5]]), torch.linspace(0, 5, 11),
                           0.25)
    assert torch.allclose(z.sum(-1), z[0].sum(-1).expand_as(z.sum(-1)), atol=1e-4)


def test_fit_lowers_the_loss_quickly():
    rng = np.random.default_rng(5)
    times = torch.tensor(np.sort(np.r_[0, rng.uniform(0, 3, 9)]), dtype=torch.float32)
    obs = odes.observe(odes.oscillator, times, torch.tensor([1.0, 0.0]), 0.0, rng)
    torch.manual_seed(0)
    m = odes.Field()
    with torch.no_grad():
        before = float(((odes.integrate(m, obs[0], times, 0.5) - obs) ** 2).mean())
    assert odes.fit(m, times, obs, 0.5, steps=60) < before / 3
