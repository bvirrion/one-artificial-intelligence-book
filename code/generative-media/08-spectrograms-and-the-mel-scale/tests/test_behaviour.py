"""What the chapter claims about spectra, windows and mel features, on small signals."""
import numpy as np
import torch
from lab import audio

SR = 16000


def test_dft_matrix_is_the_fft_and_orthogonal():
    n = 32
    k = np.arange(n)
    W = np.exp(-2j * np.pi * np.outer(k, k) / n)
    x = np.random.default_rng(0).standard_normal(n)
    assert np.allclose(W @ x, np.fft.fft(x)) and np.allclose(W @ W.conj().T, n * np.eye(n))


def test_hann_is_three_shifted_rectangles():
    n, pad = 64, 8
    rect = np.fft.fft(np.ones(n), pad * n)
    three = 0.5 * rect - 0.25 * np.roll(rect, pad) - 0.25 * np.roll(rect, -pad)
    assert np.allclose(np.fft.fft(audio.hann(n, n), pad * n), three, atol=1e-9)


def test_hann_hides_less_than_the_rectangle():
    n = 400
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * 1020 * t) + 1e-3 * np.sin(2 * np.pi * 2000 * t)
    rect = np.abs(np.fft.rfft(x))[50] / (n / 2)
    hann = np.abs(np.fft.rfft(x * audio.hann(n, n)))[50] / (n / 4)
    assert 20 * np.log10(rect) > -45 and abs(20 * np.log10(hann) + 60) < 1


def test_stft_frames_are_centred():
    x = np.random.default_rng(1).standard_normal(3000)
    spec = audio.stft(x)
    assert spec.shape == (257, 1 + 3000 // 160)
    padded = np.pad(x, 256, mode="reflect")
    assert np.allclose(np.fft.rfft(padded[160 * 7:160 * 7 + 512] * audio.hann()), spec[:, 7])


def test_torch_stft_matches_with_the_same_conventions():
    x = np.random.default_rng(2).standard_normal(4000)
    ours = audio.stft(x)
    theirs = audio.torch_stft(torch.tensor(x)).numpy()
    assert np.abs(ours - theirs).max() < 1e-9


def test_mel_scale_and_filterbank():
    assert abs(float(audio.hz_to_mel(1000)) - 1000) < 0.02
    assert abs(float(audio.mel_to_hz(audio.hz_to_mel(3000))) - 3000) < 1e-9
    bank = audio.mel_filterbank()
    assert bank.shape == (40, 257) and np.all(bank >= 0) and bank.max() <= 1 + 1e-12
    touched = (bank > 0).sum(axis=1)
    assert touched[0] < touched[-1] and np.all(np.diff(np.argmax(bank, axis=1)) >= 0)


def test_log_mel_is_finite_on_silence():
    x = np.zeros(1600)
    features = audio.log_mel(x)
    assert np.all(np.isfinite(features)) and np.allclose(features, np.log(audio.FLOOR))


def test_short_windows_separate_clicks_and_long_windows_tones():
    clicks = np.zeros(SR)
    clicks[[8000, 8080]] = 1.0
    energy = (np.abs(audio.stft(clicks, 512, 64, 8)) ** 2).sum(axis=0)
    between = energy[8040 // 8]
    assert between < 0.5 * energy[8000 // 8] and between < 0.5 * energy[8080 // 8]
    t = np.arange(SR) / SR
    tones = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 1020 * t)
    long = np.abs(audio.stft(tones, 4096, 3200, 400))[:, 5:-5].mean(axis=1)
    short = np.abs(audio.stft(tones, 512, 400, 400))[:, 5:-5].mean(axis=1)
    assert long[259] < 0.7 * min(long[256], long[261])  # 1000 Hz is bin 256, 1020 Hz near 261
    assert short[int(round(1010 / 31.25))] > 0.9 * short.max()
