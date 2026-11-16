"""Exercise 8: one input, many right answers. The target is a 200 Hz tone whose phase is drawn
anew for each of 64 examples. Three single waveforms answer all of them: the sample-by-sample
mean (best under L2), the sample-by-sample median (best under L1), and the tone at phase 0. Each
is scored by L2, L1 and the multi-resolution STFT loss, averaged over the 64 targets."""
import math

import torch
from lab import vocoder

torch.manual_seed(0)
n, sr = 4000, 16000
t = torch.arange(n) / sr
targets = 0.5 * torch.sin(2 * math.pi * 200 * t + 2 * math.pi * torch.rand(64, 1))
answers = {"mean": targets.mean(0, keepdim=True), "median": targets.median(0, keepdim=True).values,
           "one tone": 0.5 * torch.sin(2 * math.pi * 200 * t)[None]}
print(f"targets: RMS {targets.pow(2).mean().sqrt():.3f}")
print("answer     RMS      L2      L1    STFT loss")
for name, y in answers.items():
    l2 = ((y - targets) ** 2).mean()
    l1 = (y - targets).abs().mean()
    stft = vocoder.stft_loss(y.expand_as(targets), targets)
    print(f"{name:<8}  {y.pow(2).mean().sqrt():.3f}  {l2:.4f}  {l1:.4f}  {stft:9.4f}")
