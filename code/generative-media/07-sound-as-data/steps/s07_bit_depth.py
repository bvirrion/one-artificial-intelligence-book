"""Requantise a full-scale sine to fewer bits: the measured SNR against 6.02 b + 1.76 dB."""
import numpy as np
from lab import audio

sr = 16000
x = np.sin(2 * np.pi * 997 * np.arange(sr) / sr)  # 997 Hz: no period divides the second evenly


def quantise(signal, bits):
    """Round to the nearest of 2**bits evenly spaced levels across [-1, 1]."""
    step = 2 / 2**bits
    return np.clip(np.round(signal / step) * step, -1, 1 - step)


print("bits  measured SNR  6.02 b + 1.76")
for bits in (16, 12, 8, 6, 4, 2):
    y = quantise(x, bits)
    print(f"{bits:4d}  {audio.snr_db(x, y):9.2f} dB  {6.02 * bits + 1.76:9.2f} dB")
    if bits in (8, 4):
        audio.write_wav(audio.sound_path("07-sound-as-data", f"sine_{bits}bit.wav"), y)
