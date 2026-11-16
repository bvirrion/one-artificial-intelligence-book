"""Low-pass first, then keep every other sample: the 6 kHz tone no longer folds in."""
import numpy as np
from lab import audio
from scipy import signal

sr = 16000
t = np.arange(sr) / sr
x = 0.5 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 6000 * t)


def level_db(s, rate, f):
    spectrum = np.abs(np.fft.rfft(s)) / (len(s) / 2)
    return 20 * np.log10(max(spectrum[round(f * len(s) / rate)], 1e-12))


taps = signal.firwin(101, 3600, fs=sr)  # 101 taps, pass below 3.6 kHz
smooth = signal.lfilter(taps, 1.0, x)
_, gain = signal.freqz(taps, worN=[1000, 6000], fs=sr)
db = 20 * np.log10(np.abs(gain))
print(f"the filter's gain: {db[0]:.4f} dB at 1 kHz, {db[1]:.1f} dB at 6 kHz")
for name, y in (("no filter", x[::2]), ("filter, then every other", smooth[::2]),
                ("lab.audio.resample", audio.resample(x, sr, sr // 2))):
    print(f"{name:>24}: 1 kHz {level_db(y, sr // 2, 1000):6.1f} dB, "
          f"2 kHz {level_db(y, sr // 2, 2000):6.1f} dB")
path = audio.sound_path("07-sound-as-data", "filtered_8k.wav")
audio.write_wav(path, smooth[::2], sr=sr // 2)
