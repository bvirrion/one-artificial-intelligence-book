"""The short-time Fourier transform of an utterance: 25 ms Hann windows every 10 ms."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, alignment = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
print(f"{len(wave)} samples, {len(wave) / audio.SR:.3f} s; phonemes:",
      " ".join(p for p, _, _ in alignment))

n_fft, win, hop = audio.N_FFT, audio.WIN, audio.HOP
spec = audio.stft(wave, n_fft, win, hop)
print(f"window {win} samples ({1000 * win / audio.SR:.0f} ms) in an FFT of {n_fft}, "
      f"hop {hop} ({1000 * hop / audio.SR:.0f} ms)")
print(f"STFT: {spec.shape[0]} bins x {spec.shape[1]} frames, {spec.dtype}; "
      f"1 + {len(wave)} // {hop} = {1 + len(wave) // hop}")
print(f"bins every {audio.SR / n_fft:.2f} Hz; frame k is centred on sample k * {hop}")

# the same frame by hand: pad by reflection, cut, window, transform
padded = np.pad(wave.astype(np.float64), n_fft // 2, mode="reflect")
k = 50
frame = padded[k * hop:k * hop + n_fft] * audio.hann(win, n_fft)
difference = np.abs(np.fft.rfft(frame) - spec[:, k]).max()
print(f"frame {k} by hand: largest difference {difference:.1e}")
