"""Two int16 waveforms added in int16: past 32,767 the sum wraps round to negative."""
import numpy as np
from lab import audio, speech


def loud(speaker):
    """An utterance as int16, scaled to peak at -1 dBFS, as a mixed track often is."""
    x = speech.utterance(4, speaker=speaker).wave
    return np.round(x / np.abs(x).max() * 10 ** (-1 / 20) * 32767).astype(np.int16)


a, b = loud("S1"), loud("S3")
n = min(len(a), len(b))
wrapped = a[:n] + b[:n]  # numpy keeps int16 and wraps, without a warning
exact = a[:n].astype(np.int32) + b[:n].astype(np.int32)
bad = wrapped != exact
print(f"{n} samples; {bad.sum()} wrapped ({bad.mean():.2%}), the worst by "
      f"{np.abs(wrapped.astype(np.int32) - exact).max()}")
print("where it first wraps:", exact[bad][:3], "became", wrapped[bad][:3])
safe = np.clip(exact, -32768, 32767).astype(np.int16)
for name, s in (("wrapped", wrapped), ("summed in int32, clipped", safe)):
    audio.write_wav(audio.sound_path("07-sound-as-data", f"sum_{name.split()[0]}.wav"),
                    s / 32767)
    jump = np.abs(np.diff(s.astype(np.int32))).max()
    print(f"{name:>24}: largest jump between neighbours {jump}")
