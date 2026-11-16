"""One bin of a tone's STFT, frame by frame: the magnitude stays, the phase turns."""
import numpy as np
from lab import audio

sr, f, hop = audio.SR, 1010.0, audio.HOP
x = 0.5 * np.sin(2 * np.pi * f * np.arange(sr) / sr)
spec = audio.stft(x)
k = round(f * audio.N_FFT / sr)  # the nearest bin: 32, at 1000 Hz
print(f"{f:.0f} Hz, bin {k} ({k * sr / audio.N_FFT:.0f} Hz); frames {hop} samples apart")
print("frame  magnitude   phase (rad)   advance")
for t in range(10, 16):
    advance = np.angle(spec[k, t] / spec[k, t - 1])
    print(f"{t:5d}  {abs(spec[k, t]):9.3f}   {np.angle(spec[k, t]):11.3f}   {advance:7.3f}")
expected = (2 * np.pi * f * hop / sr + np.pi) % (2 * np.pi) - np.pi
print(f"2 pi f hop / sr, wrapped to (-pi, pi]: {expected:.3f}")
