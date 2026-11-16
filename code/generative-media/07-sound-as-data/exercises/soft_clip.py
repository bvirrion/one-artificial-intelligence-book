"""Exercise 6: +12 dB of gain on speech, clipped hard or softly with tanh: the energy above
4 kHz and the largest sample."""
import numpy as np
from lab import speech

x = speech.utterance(4, speaker="S1").wave.astype(np.float64) * 10 ** (12 / 20)


def high_db(s, above=4000):
    power = np.abs(np.fft.rfft(s)) ** 2
    hz = np.fft.rfftfreq(len(s), 1 / 16000)
    return 10 * np.log10(power[hz >= above].sum() / power.sum())


for name, y in (("no gain", x / 10 ** (12 / 20)), ("hard clip", np.clip(x, -1, 1)),
                ("tanh", np.tanh(x))):
    print(f"{name:>9}: energy above 4 kHz {high_db(y):6.1f} dB, peak {np.abs(y).max():.3f}")
