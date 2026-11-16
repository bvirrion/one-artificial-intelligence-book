"""Problem: the budget of a sound file. For each phoneme of 40 utterances of lab.speech, the share
of its energy below 2, 3, 4 and 6 kHz; and the SNR of the speech requantised to 4 to 16 bits."""
from collections import defaultdict

import numpy as np
from lab import audio, speech

CUTS = (2000, 3000, 4000, 6000)
share = defaultdict(lambda: np.zeros(len(CUTS) + 1))  # energy below each cut, then the total
level = defaultdict(lambda: np.zeros(2))  # sum of squares and number of samples
waves = []
for u in speech.corpus(40, seed=3):
    waves.append(u.wave.astype(np.float64))
    for p, start, end in u.alignment:
        seg = u.wave[round(start * u.sr):round(end * u.sr)].astype(np.float64)
        if len(seg) < 64:
            continue
        power = np.abs(np.fft.rfft(seg)) ** 2
        hz = np.fft.rfftfreq(len(seg), 1 / u.sr)
        share[p] += [power[hz < c].sum() for c in CUTS] + [power.sum()]
        level[p] += [(seg ** 2).sum(), len(seg)]
print("phoneme  below 2 kHz  3 kHz  4 kHz  6 kHz   RMS dBFS")
for p in sorted(share, key=lambda p: share[p][2] / share[p][-1]):
    s = share[p][:-1] / share[p][-1]
    rms = 10 * np.log10(level[p][0] / level[p][1])
    print(f"{p:>7}  " + "  ".join(f"{v:6.1%}" for v in s) + f"  {rms:9.1f}")
x = np.concatenate(waves)
print(f"speech: RMS {audio.rms_dbfs(x):.2f} dBFS, peak {audio.peak_dbfs(x):.2f} dBFS")
for bits in (4, 6, 8, 10, 12, 16):
    step = 2 / 2**bits
    y = np.clip(np.round(x / step) * step, -1, 1 - step)
    print(f"{bits:2d} bits: SNR {audio.snr_db(x, y):6.2f} dB (sine formula {6.02 * bits + 1.76:6.2f})")
