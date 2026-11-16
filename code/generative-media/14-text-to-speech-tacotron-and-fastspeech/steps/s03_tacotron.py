"""An attention-based acoustic model, Tacotron 2's shape at a small size: sizes, shapes, and
the cached run's log (teacher forcing, L1 on the frames plus the stop flag's cross-entropy)."""

import torch
from lab import tts

model, run = tts.tts("attention")
count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
print(
    f"encoder {count(model.encoder):,}; pre-net {count(model.prenet):,}; attention"
    f" {count(model.attention):,}; decoder {count(model) - count(model.encoder):,} in all;"
    f" total {count(model):,}"
)
u = tts.corpus(1, seed=3)[0]
b = tts.collate([tts.example(u)])
with torch.no_grad():
    frames, stop, weights = model(b["tokens"], b["n_tok"], b["mel"])
print(
    f"{b['n_tok'].item()} tokens, {b['n_mel'].item()} frames ->"
    f" {weights.shape[1]} decoder steps"
    f" of {tts.R} frames; weights {tuple(weights.shape[1:])}"
)
print("step   loss")
for step, loss in run["log"][::3]:
    print(f"{step:4d}   {loss:.3f}")
print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
