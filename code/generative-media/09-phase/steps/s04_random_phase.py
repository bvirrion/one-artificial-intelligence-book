"""Keep every magnitude, give every bin a random phase, and listen."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, _ = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
magnitude = np.abs(audio.stft(x))
rng = np.random.default_rng(0)
phase = np.exp(2j * np.pi * rng.random(magnitude.shape))
y = audio.istft(magnitude * phase, length=len(x))
print(f"random phase: SNR against the original {audio.snr_db(x, y):.2f} dB; "
      f"RMS {audio.rms_dbfs(y):.1f} dBFS against {audio.rms_dbfs(x):.1f}")
for name, signal in (("original", x), ("random_phase", y)):
    info = audio.write_wav(audio.sound_path("09-phase", f"{name}.wav"), signal)
    print(f"wrote {name}.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
