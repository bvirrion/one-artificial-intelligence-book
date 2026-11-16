"""What the chapter claims about sampled sound, on small signals with known answers."""
import numpy as np
from lab import audio, speech

SR = 16000
T = np.arange(SR) / SR


def peak_hz(x, rate):
    spectrum = np.abs(np.fft.rfft(x))
    return np.argmax(spectrum) * rate / len(x)


def test_wav_round_trip_errs_by_at_most_half_a_step(tmp_path):
    x = 0.5 * np.sin(2 * np.pi * 440 * T)
    info = audio.write_wav(tmp_path / "tone.wav", x)
    y, sr = audio.read_wav(tmp_path / "tone.wav")
    assert sr == SR and (tmp_path / "tone.wav").stat().st_size == 44 + 2 * SR
    assert np.abs(x - y).max() <= 0.5 / 32767 + 1e-12 and info["clipped"] == 0


def test_a_tone_above_nyquist_folds_back():
    for f, heard in ((5000, 3000), (7000, 1000), (3000, 3000)):
        x = np.sin(2 * np.pi * f * np.arange(8000) / 8000)
        assert abs(peak_hz(x, 8000) - heard) < 1.5


def test_440_hz_at_800_hz_is_minus_360_hz():
    n = np.arange(800)
    assert np.allclose(np.sin(2 * np.pi * 440 * n / 800), -np.sin(2 * np.pi * 360 * n / 800), atol=1e-9)


def test_resample_removes_what_decimation_folds():
    x = 0.5 * np.sin(2 * np.pi * 1000 * T) + 0.1 * np.sin(2 * np.pi * 6000 * T)
    naive, good = x[::2], audio.resample(x, SR, SR // 2)
    at_2k = [np.abs(np.fft.rfft(y))[2000] / 4000 for y in (naive, good)]
    assert 20 * np.log10(at_2k[0]) > -21 and 20 * np.log10(at_2k[1]) < -70


def test_levels_of_a_sine_in_dbfs():
    x = np.sin(2 * np.pi * 997 * T)
    assert abs(audio.rms_dbfs(x) + 3.01) < 0.01 and abs(audio.peak_dbfs(x)) < 1e-3
    assert abs(audio.rms_dbfs(0.5 * x) + 9.03) < 0.01


def test_each_bit_buys_six_db_near_the_formula():
    x = np.sin(2 * np.pi * 997 * T)
    for bits in (12, 16):
        step = 2 / 2**bits
        y = np.clip(np.round(x / step) * step, -1, 1 - step)
        assert abs(audio.snr_db(x, y) - (6.02 * bits + 1.76)) < 0.3


def test_int16_sum_wraps_and_int32_does_not():
    a = np.array([30000, -30000], dtype=np.int16)
    wrapped = a + a
    assert wrapped.dtype == np.int16 and wrapped[0] < 0 and wrapped[1] > 0
    assert (a.astype(np.int32) + a).tolist() == [60000, -60000]


def test_write_wav_clips_and_counts(tmp_path):
    info = audio.write_wav(tmp_path / "loud.wav", np.array([0.0, 1.5, -2.0, 0.5]))
    y, _ = audio.read_wav(tmp_path / "loud.wav")
    assert info["clipped"] == 2 and y.max() <= 1 and y.min() >= -1


def test_utterance_alignment_is_inside_the_wave():
    u = speech.utterance(4, speaker="S1")
    assert u.sr == SR and len(u.wave) == round(u.seconds * SR)
    assert abs(audio.rms_dbfs(u.wave) + 20) < 0.01 and np.abs(u.wave).max() < 1
