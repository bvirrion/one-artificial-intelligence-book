"""Overlap-add: invert each frame, window it again, add, divide by the summed squares."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, _ = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
x = wave.astype(np.float64)
spec = audio.stft(x)
back = audio.istft(spec, length=len(x))
print(f"{len(x)} samples -> {spec.shape} -> {len(back)} samples")
print(f"largest error of the round trip: {np.abs(back - x).max():.1e}")
print(f"SNR of the round trip: {audio.snr_db(x, back):.1f} dB")
