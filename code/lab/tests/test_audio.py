"""lab.audio: the conventions Book 13 fixes once (STFT, mel, levels, WAV files, Griffin-Lim)."""
import numpy as np
import pytest
import torch
from lab import audio

SR = 16000


def tone(freq, seconds=0.5, amp=1.0):
    return amp * np.sin(2 * np.pi * freq * np.arange(int(SR * seconds)) / SR)


def test_levels_of_a_full_scale_sine_and_of_silence():
    assert audio.rms_dbfs(tone(440)) == pytest.approx(-3.0103, abs=1e-3)
    assert audio.peak_dbfs(tone(440, amp=0.5)) == pytest.approx(-6.0206, abs=1e-3)
    assert audio.rms_dbfs(np.zeros(100)) == float("-inf")
    x = tone(440)
    assert audio.snr_db(x, x + 0.01 * x) == pytest.approx(40.0, abs=1e-6)


def test_stft_shape_peak_bin_and_exact_inverse():
    x = tone(1000) + 0.01 * np.random.default_rng(0).standard_normal(SR // 2)
    spec = audio.stft(x)
    assert spec.shape == (257, 1 + len(x) // 160)
    assert np.argmax(np.abs(spec[:, 20])) == 32  # 1000 Hz * 512 / 16000
    assert np.max(np.abs(audio.istft(spec, length=len(x)) - x)) < 1e-10


def test_window_is_periodic_hann_centred_in_the_fft():
    w = audio.hann()
    assert len(w) == 512 and w[:56].sum() == 0 and w[456:].sum() == 0
    assert w[56 + 200] == pytest.approx(1.0)  # periodic: the peak is at win / 2


def test_torch_features_match_numpy():
    x = tone(300) + 0.3 * tone(2500)
    spec = audio.torch_stft(torch.tensor(x)).numpy()
    assert np.max(np.abs(spec - audio.stft(x))) < 1e-9
    mel = audio.torch_log_mel(torch.tensor(x)).numpy()
    assert np.max(np.abs(mel - audio.log_mel(x))) < 1e-9


def test_mel_scale_and_filterbank():
    assert audio.hz_to_mel(700.0) == pytest.approx(2595 * np.log10(2))
    assert audio.mel_to_hz(audio.hz_to_mel(1234.5)) == pytest.approx(1234.5)
    bank = audio.mel_filterbank()
    assert bank.shape == (40, 257)
    assert bank.max(axis=1).min() > 0.5  # every band reaches near its peak of 1
    inner = bank[:, 2:240].sum(axis=0)
    assert np.allclose(inner, 1.0, atol=1e-9)  # neighbouring triangles add to one
    assert np.all(np.diff(np.argmax(bank, axis=1)) >= 0)


def test_log_mel_floor_on_silence():
    assert np.allclose(audio.log_mel(np.zeros(1600)), np.log(1e-5))


def test_resample_keeps_a_low_tone_and_removes_one_above_the_new_nyquist():
    low, high = audio.resample(tone(500), SR, 8000), audio.resample(tone(5000), SR, 8000)
    assert len(low) == SR // 4
    assert audio.rms_dbfs(low[200:-200]) == pytest.approx(-3.01, abs=0.1)
    assert audio.rms_dbfs(high[200:-200]) < -40


def test_wav_round_trip_counts_clipping(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    path = audio.sound_path("07-sound-as-data", "x.wav")
    assert path == tmp_path / "sounds" / "generative-media" / "07-sound-as-data" / "x.wav"
    x = tone(440, 0.25, 0.5)
    x[:3] = [1.5, -2.0, 1.0]
    info = audio.write_wav(path, x)
    assert info["clipped"] == 2 and info["path"].startswith(".lab-cache/sounds/")
    assert info["seconds"] == pytest.approx(0.25)
    y, sr = audio.read_wav(path)
    assert sr == SR and y.dtype == np.float32
    assert np.max(np.abs(y[3:] - x[3:])) < 1 / 32767 and y[1] == -1.0
    assert "2 clipped" in audio.describe(info)


def test_griffin_lim_converges_and_momentum_helps():
    rng = np.random.default_rng(1)
    x = tone(220, 0.4) * np.hanning(6400) + 0.3 * tone(660, 0.4) + 0.02 * rng.standard_normal(6400)
    mag = np.abs(audio.stft(x))
    trace = []
    slow = audio.griffin_lim(mag, n_iter=20, length=len(x), log=lambda i, c: trace.append(c))
    fast = audio.griffin_lim(mag, n_iter=20, momentum=0.99, length=len(x))
    sc = [audio.spectral_convergence(mag, np.abs(audio.stft(y))) for y in (slow, fast)]
    assert len(trace) == 20 and trace[-1] < trace[0] / 2
    assert sc[1] < sc[0]
    np.testing.assert_array_equal(slow, audio.griffin_lim(mag, n_iter=20, length=len(x)))
