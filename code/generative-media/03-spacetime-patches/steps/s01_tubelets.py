"""Cut a clip into tubelets of t frames and p x p pixels, and count the tokens."""
import torch
from lab import clips, spacetime

clip = clips.make_clip(3, frames=16, size=32, objects=2)
x = torch.from_numpy(clip.video)[None] * 2 - 1  # (1, 16, 3, 32, 32) in [-1, 1]
print(f"clip {tuple(x.shape[1:])}: {x[0].numel():,} numbers, {16 * 32 * 32:,} pixel positions")
print(f"{'tubelet (t, p, p)':>18} {'tokens':>7} {'numbers per token':>18}")
for t, p in ((1, 4), (2, 4), (4, 4), (4, 8), (16, 8)):
    tokens = spacetime.tubelets(x, t, p)
    print(f"{f'({t}, {p}, {p})':>18} {tokens.shape[1]:>7} {tokens.shape[2]:>18}")
