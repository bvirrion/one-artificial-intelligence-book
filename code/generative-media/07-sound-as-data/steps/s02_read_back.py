"""Read the file back: what is stored is 16-bit integers, and the round trip loses a little."""
import numpy as np
from lab import audio
from scipy.io import wavfile

path = audio.sound_path("07-sound-as-data", "tone_440.wav")
sr, stored = wavfile.read(path)
print("stored:", stored.dtype, stored.shape, "at", sr, "Hz; first samples:", stored[:4])
print(f"file: {path.stat().st_size} bytes = 44 of header + {stored.nbytes} of samples")
x = 0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
back, _ = audio.read_wav(path)
error = np.abs(back - x).max()
print(f"largest error of the round trip: {error:.2e}; half a step is {0.5 / 32767:.2e}")
