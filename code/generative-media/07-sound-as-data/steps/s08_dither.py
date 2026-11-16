"""A quiet tone at 8 bits: without dither its error is harmonics; with dither, a flat hiss."""
import numpy as np
from lab import audio

sr, step = 16000, 2 / 2**8
t = np.arange(sr) / sr
x = 1.5 * step * np.sin(2 * np.pi * 500 * t)  # a tone 1.5 steps high
rng = np.random.default_rng(0)
dither = (rng.random(sr) - rng.random(sr)) * step  # triangular, two steps wide


def spectrum_db(s):
    return 20 * np.log10(np.abs(np.fft.rfft(s)) / (sr / 2) + 1e-12)  # bin k is k Hz


for name, y in (("plain", np.round(x / step) * step),
                ("dithered", np.round((x + dither) / step) * step)):
    s = spectrum_db(y)
    floor = np.median(s[2000:7000])
    print(f"{name:>8} (dB): tone {s[500]:5.1f}, at 1.5 and 2.5 kHz {s[1500]:6.1f} "
          f"{s[2500]:6.1f}, floor {floor:6.1f}; SNR {audio.snr_db(x, y):4.1f}")
    audio.write_wav(audio.sound_path("07-sound-as-data", f"quiet_{name}.wav"), 30 * y)
