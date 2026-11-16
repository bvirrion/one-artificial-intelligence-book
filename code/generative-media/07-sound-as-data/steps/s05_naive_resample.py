"""16 kHz down to 8 kHz by keeping every other sample: a 6 kHz tone comes back at 2 kHz."""
import numpy as np
from lab import audio

sr = 16000
t = np.arange(sr) / sr
x = 0.5 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 6000 * t)


def level_db(signal, rate, f):
    """The level of frequency f in a one-second signal, in dB against a sine of amplitude 1."""
    spectrum = np.abs(np.fft.rfft(signal)) / (len(signal) / 2)
    return 20 * np.log10(max(spectrum[round(f * len(signal) / rate)], 1e-12))


y = x[::2]  # 8,000 samples a second
for f in (1000, 2000, 6000):
    print(f"{f:5d} Hz: {level_db(x, sr, f):7.1f} dB at 16 kHz", end="")
    print(f", {level_db(y, sr // 2, f):7.1f} dB at 8 kHz" if f < 4000 else "")
audio.write_wav(audio.sound_path("07-sound-as-data", "naive_8k.wav"), y, sr=sr // 2)
