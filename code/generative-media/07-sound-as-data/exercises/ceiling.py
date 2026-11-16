"""Exercise 7: a full-scale sine rounded to b bits by s07's quantiser, whose top level is
1 - step, and by a mid-rise quantiser of the same 2**b levels placed symmetrically."""
import numpy as np
from lab import audio

sr = 16000
x = np.sin(2 * np.pi * 997 * np.arange(sr) / sr)


def twos_complement(signal, bits):
    step = 2 / 2**bits
    return np.clip(np.round(signal / step) * step, -1, 1 - step)


def mid_rise(signal, bits):
    step = 2 / 2**bits
    return np.clip((np.floor(signal / step) + 0.5) * step, -1 + step / 2, 1 - step / 2)


print("bits  two's complement  mid-rise  6.02 b + 1.76")
for bits in (1, 2, 4, 6, 8):
    a, b = audio.snr_db(x, twos_complement(x, bits)), audio.snr_db(x, mid_rise(x, bits))
    print(f"{bits:4d}  {a:13.2f} dB  {b:6.2f} dB  {6.02 * bits + 1.76:9.2f} dB")
for name, q in (("two's complement", twos_complement), ("mid-rise", mid_rise)):
    print(f"levels at 1 bit, {name}:", [float(v) + 0.0 for v in np.unique(q(x, 1))])
