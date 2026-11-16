"""A duration-based acoustic model, FastSpeech's shape at a small size: the length regulator,
the sizes, and the cached run's log (squared error on frames and on log-durations)."""

import torch
from lab import tts

h = torch.arange(1.0, 4.0)[None, :, None]  # three tokens, one number each
print(
    "length regulator, durations 2, 0, 3:",
    tts.length_regulate(h, torch.tensor([[2, 0, 3]]))[0, :, 0].tolist(),
)
model, run = tts.tts("duration")
count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
print(
    f"text blocks {count(model.text):,}; duration predictor {count(model.duration):,};"
    f" frame blocks {count(model.frames_net):,}; total {count(model):,}"
)
print("step   loss")
for step, loss in run["log"][::3]:
    print(f"{step:4d}   {loss:.3f}")
print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
