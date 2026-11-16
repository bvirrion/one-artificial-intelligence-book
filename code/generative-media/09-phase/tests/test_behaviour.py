"""What the chapter claims about phase, overlap-add and Griffin-Lim, on small signals."""
import numpy as np
from lab import audio

SR = 16000
RNG = np.random.default_rng(0)
X = RNG.standard_normal(4000) * np.hanning(4000)


def test_istft_inverts_stft():
    assert np.abs(audio.istft(audio.stft(X), length=len(X)) - X).max() < 1e-12


def test_hann_overlap_add_conditions():
    n = 400
    w = audio.hann(n, n)
    def total(v, hop):
        s = np.zeros(8 * n)
        for start in range(0, len(s) - n + 1, hop):
            s[start:start + n] += v
        return s[n:-n]
    assert np.allclose(total(w, 200), 1) and np.allclose(total(w, 100), 2)
    assert np.allclose(total(w ** 2, 100), 1.5) and np.ptp(total(w ** 2, 200)) > 0.49
    assert np.ptp(total(w, 160)) > 0.1


def test_phase_advances_by_two_pi_f_hop_over_sr():
    f = 1010.0
    spec = audio.stft(0.5 * np.sin(2 * np.pi * f * np.arange(SR) / SR))
    advance = np.angle(spec[32, 21] / spec[32, 20])
    assert np.isclose(advance, (2 * np.pi * f * 160 / SR + np.pi) % (2 * np.pi) - np.pi, atol=1e-6)
    assert np.allclose(np.abs(spec[32, 10:30]), np.abs(spec[32, 10]), rtol=1e-4)


def test_sign_and_whole_hop_shift_keep_magnitudes():
    mag = np.abs(audio.stft(X))
    assert np.allclose(np.abs(audio.stft(-X)), mag)
    y = np.concatenate([np.zeros(160), X, np.zeros(800)])
    z = np.concatenate([X, np.zeros(960)])
    assert np.allclose(np.abs(audio.stft(y))[:, 3:20], np.abs(audio.stft(z))[:, 2:19])


def test_stft_of_istft_is_a_projection():
    c = audio.stft(X) * np.exp(2j * np.pi * RNG.random((257, 26)))
    once = audio.stft(audio.istft(c, length=len(X)))
    twice = audio.stft(audio.istft(once, length=len(X)))
    assert np.abs(twice - once).max() < 1e-9 * np.abs(once).max()
    assert np.linalg.norm(once) < np.linalg.norm(c)


def test_spectral_convergence_ends():
    mag = np.abs(audio.stft(X))
    assert audio.spectral_convergence(mag, mag) == 0 and audio.spectral_convergence(mag, 0 * mag) == 1


def test_griffin_lim_never_rises_and_momentum_zero_is_plain():
    mag = np.abs(audio.stft(X))
    plain, fast = [], []
    a = audio.griffin_lim(mag, n_iter=20, length=len(X), log=lambda i, sc: plain.append(sc))
    b = audio.griffin_lim(mag, n_iter=20, momentum=0.0, length=len(X), log=lambda i, sc: fast.append(sc))
    assert np.all(np.diff(plain) <= 1e-12) and plain[-1] < plain[0] / 2
    assert np.array_equal(a, b) and plain == fast
