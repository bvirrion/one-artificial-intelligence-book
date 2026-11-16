"""Undo the mel filterbank by least squares: what 40 bands keep of 257 bins, what they lose."""
import numpy as np
from lab import audio, speech
from scipy.signal import find_peaks

phonemes = speech.read("sa mele lio pu")
wave, alignment = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
magnitude = np.abs(audio.stft(wave))
bank = audio.mel_filterbank()
back = np.maximum(np.linalg.pinv(bank) @ (bank @ magnitude), 0)  # the least-squares bins, >= 0
print(f"filterbank {bank.shape}, rank {np.linalg.matrix_rank(bank)}: "
      f"{bank.shape[1] - np.linalg.matrix_rank(bank)} directions of the spectrum are lost")
whole = audio.spectral_convergence(magnitude, back)
print(f"spectral convergence of the rebuilt magnitude: {whole:.3f}")
freqs = np.arange(len(bank[0])) * audio.SR / audio.N_FFT
for low, high in ((0, 1000), (1000, 4000), (4000, 8000)):
    band = (freqs >= low) & (freqs < high)
    error = audio.spectral_convergence(magnitude[band], back[band])
    print(f"  {low:4d} to {high:4d} Hz: {band.sum():3d} bins, spectral convergence"
          f" {error:.3f}")

p, s, e = next(a for a in alignment if a[0] == "a")
frame = round((s + e) / 2 * 100)
spacing = {}
for name, spec in (("original", magnitude), ("rebuilt", back)):
    db = 20 * np.log10(spec[:, frame] + 1e-9)
    peaks, _ = find_peaks(db[freqs < 2000], prominence=6)
    print(f"{name:>8}: {len(peaks):2d} peaks below 2 kHz in the middle of /a/, "
          f"first at {', '.join(f'{f:.0f}' for f in freqs[peaks[:4]])} Hz")
    spacing[name] = np.median(np.diff(freqs[peaks]))
centres = audio.mel_to_hz(np.linspace(0, float(audio.hz_to_mel(audio.SR / 2)), 42))[1:-1]
coarse = np.argmax(np.diff(centres) > spacing["original"] / 2)  # fewer than 2 bands a harmonic
print(f"harmonics {spacing['original']:.0f} Hz apart; filter centres are more than "
      f"{spacing['original'] / 2:.1f} Hz apart from filter {coarse + 1},"
      f" {centres[coarse]:.0f} Hz")
