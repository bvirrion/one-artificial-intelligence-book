"""100 frames a second against about 10 letters a second: an encoder that attends over every
frame pays for the square of the length. Two convolutions of stride 2 keep one frame in 4."""
import numpy as np
import torch
from lab import asr, speech

utterances = speech.corpus(200, seed=0)
seconds = np.array([u.seconds for u in utterances])
letters = np.array([len(asr.encode(u.text)) for u in utterances])
print(f"200 utterances: {seconds.mean():.2f} s, {letters.mean():.1f} letters,"
      f" {np.mean(letters / seconds):.1f} letters a second")
sub = asr.Subsample(96)
u = utterances[0]
f = asr.features(u.wave)
h, n = sub(f[None], torch.tensor([f.shape[1]]))
print(f"{f.shape[1]} frames of {f.shape[0]} bands -> {int(n[0])} vectors of {h.shape[-1]}")
for name, rate in (("frames", 100), ("after subsampling", 25)):
    T = rate * seconds.mean()
    print(f"{name:<18} {rate:3d} a second: {T:5.0f} positions, {T * T:9,.0f} attention scores"
          f" a head and layer")
