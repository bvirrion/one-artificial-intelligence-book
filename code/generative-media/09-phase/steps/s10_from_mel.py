"""Griffin-Lim from a log-mel spectrogram: first undo the filterbank, then find a phase."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, _ = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
mel = np.exp(audio.log_mel(x))  # back from the log; the floor stays
guess = np.maximum(np.linalg.pinv(audio.mel_filterbank()) @ mel, 0)
sc = audio.spectral_convergence(magnitude, guess)
print(f"magnitudes from the mel bands: spectral convergence {sc:.3f}")
for name, mag in (("true magnitudes", magnitude), ("from log-mel", guess)):
    y = audio.griffin_lim(mag, n_iter=100, seed=0, length=len(x))
    sc = audio.spectral_convergence(magnitude, np.abs(audio.stft(y)))
    print(f"Griffin-Lim, 100 iterations, {name:>15}: against the true magnitudes {sc:.3f}")
    audio.write_wav(audio.sound_path("09-phase", f"gl_{name.split()[-1]}.wav"), y)
