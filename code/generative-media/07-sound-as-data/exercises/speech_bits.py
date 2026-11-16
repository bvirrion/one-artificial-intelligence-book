"""Exercise 5: speech at -20 dBFS requantised to 8 bits, against a full-scale sine."""
import numpy as np
from lab import audio, speech

x = speech.utterance(4, speaker="S1").wave.astype(np.float64)
for name, s in (("speech", x), ("speech, peak at 0 dBFS", x / np.abs(x).max())):
    step = 2 / 2**8
    y = np.clip(np.round(s / step) * step, -1, 1 - step)
    print(f"{name:>22}: RMS {audio.rms_dbfs(s):6.2f} dBFS, SNR at 8 bits {audio.snr_db(s, y):5.2f} dB")
print(f"full-scale sine formula at 8 bits: {6.02 * 8 + 1.76:.2f} dB")
