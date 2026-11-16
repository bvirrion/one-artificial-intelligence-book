"""Griffin-Lim after 10, 50 and 200 iterations: magnitudes close, waveform far."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, _ = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
print("iterations   spectral convergence   SNR against the original")
for n in (10, 50, 200):
    y = audio.griffin_lim(magnitude, n_iter=n, seed=0, length=len(x))
    sc = audio.spectral_convergence(magnitude, np.abs(audio.stft(y)))
    print(f"{n:10d}   {sc:20.4f}   {audio.snr_db(x, y):12.2f} dB")
    audio.write_wav(audio.sound_path("09-phase", f"griffin_lim_{n}.wav"), y)
