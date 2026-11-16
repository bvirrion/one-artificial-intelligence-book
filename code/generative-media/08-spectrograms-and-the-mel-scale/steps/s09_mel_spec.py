"""The log-mel spectrogram: 40 bands a frame; its size against the waveform and the STFT."""
import numpy as np
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, alignment = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
magnitude = np.abs(audio.stft(wave))
mel = audio.mel_filterbank() @ magnitude
features = audio.log_mel(wave)
print(f"magnitude {magnitude.shape} -> mel {mel.shape} -> log-mel {features.shape}")
same = np.allclose(np.log(np.maximum(mel, audio.FLOOR)), features)
print(f"same as lab.audio.log_mel: {same}")

arrays = {"waveform": wave, "magnitude spectrogram": magnitude, "log-mel": features}
for name, array in arrays.items():
    print(f"{name:>22}: {array.size:6d} numbers, {4 * array.size / 1000:6.1f} kB as float32")
print(f"log-mel values from {features.min():.2f} to {features.max():.2f}; "
      f"in the silence {features[:, 2].max():.2f}")
s_frames = [round(t * 100) for p, s, e in alignment if p == "s" for t in (s, e)]
loud = np.sort(features[:, s_frames[0]:s_frames[1]].mean(axis=1).argsort()[::-1][:3])
centres = audio.mel_to_hz(np.linspace(0, float(audio.hz_to_mel(audio.SR / 2)), 42))[1:-1]
print(f"/s/ is loudest in bands {(loud + 1).tolist()} of 40, centred at "
      f"{', '.join(f'{c:.0f}' for c in centres[loud])} Hz")
