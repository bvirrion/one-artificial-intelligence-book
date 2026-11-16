"""Exercise 4: an utterance with /s/ brought from 16 kHz to 8 kHz, naively and with
lab.audio.resample: the energy in 3 to 4 kHz, where /s/ (3.8 to 7.5 kHz) folds."""
import numpy as np
from lab import audio, speech

u = next(u for u in speech.corpus(50, seed=4) if "s" in u.phonemes)
x = u.wave.astype(np.float64)


def band_db(s, sr, lo, hi):
    power = np.abs(np.fft.rfft(s)) ** 2
    hz = np.fft.rfftfreq(len(s), 1 / sr)
    return 10 * np.log10(power[(hz >= lo) & (hz < hi)].sum() / power.sum())


print(f"{u.text!r}: energy in 3 to 4 kHz, against the whole")
print(f"   16 kHz original: {band_db(x, 16000, 3000, 4000):6.1f} dB")
for name, y in (("every other sample", x[::2]), ("lab.audio.resample", audio.resample(x, 16000, 8000))):
    print(f"{name:>18}: {band_db(y, 8000, 3000, 4000):6.1f} dB")
