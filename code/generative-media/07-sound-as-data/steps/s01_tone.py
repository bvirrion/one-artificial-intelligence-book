"""A 440 Hz tone, one second at 16 kHz: an array of 16,000 numbers, then a WAV file."""
import numpy as np
from lab import audio

sr, f = 16000, 440.0
t = np.arange(sr) / sr  # the time of each sample, in seconds
x = 0.5 * np.sin(2 * np.pi * f * t)
print(x.dtype, x.shape, "first samples:", x[:4].round(4))
print(f"{f:.0f} Hz at {sr} samples a second: {sr / f:.2f} samples a period")
info = audio.write_wav(audio.sound_path("07-sound-as-data", "tone_440.wav"), x)
print(f"wrote tone_440.wav: {info['seconds']:.2f} s, RMS {info['rms_dbfs']:.1f} dBFS, "
      f"peak {info['peak_dbfs']:.1f} dBFS, {info['clipped']} samples clipped")
