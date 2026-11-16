"""The log of a silent frame is -inf; a model fed it learns NaN. The fix is a floor."""
import numpy as np
import torch
from lab import audio, speech

phonemes = speech.read("sa mele lio pu")
wave, alignment = speech.synthesize(phonemes, speech.BY_NAME["S1"], seed=0)
mel = audio.mel_filterbank() @ np.abs(audio.stft(wave))
with np.errstate(divide="ignore"):
    raw = np.log(mel)  # no floor
print(f"cells of exactly 0: {int((mel == 0).sum())};"
      f" -inf after log: {int(np.isinf(raw).sum())}, "
      f"in {int(np.isinf(raw).any(axis=0).sum())} of {mel.shape[1]} frames")

voiced = np.zeros(mel.shape[1], dtype=np.float32)  # target: is a vowel sounding in this frame?
for p, s, e in alignment:
    if p in speech.VOWELS:
        voiced[round(s * 100):round(e * 100)] = 1.0


def train(features, steps=200):
    torch.manual_seed(0)
    x, y = torch.tensor(features.T, dtype=torch.float32), torch.tensor(voiced)
    model = torch.nn.Linear(x.shape[1], 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    for step in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (0, 1, steps - 1):
            print(f"  step {step:3d}: loss {loss.item():.4f}, weights finite: "
                  f"{bool(torch.isfinite(model.weight).all())}")


print("log without a floor:")
train(raw)
print(f"log with the floor {audio.FLOOR:g} (lab.audio.log_mel):")
train(np.log(np.maximum(mel, audio.FLOOR)))
