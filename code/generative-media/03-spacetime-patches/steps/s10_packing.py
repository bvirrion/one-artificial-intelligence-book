"""Clips of different lengths and sizes in one sequence, with a block-diagonal mask."""
import torch
from lab import spacetime

torch.manual_seed(0)
clips = [torch.randn(1, 8, 3, 16, 16), torch.randn(1, 4, 3, 16, 16),
         torch.randn(1, 8, 3, 8, 8)]
embed = spacetime.TubeletEmbed(3, 64, t=2, p=4)
layer = spacetime.PackedAttention(64, heads=4)
with torch.no_grad():
    sets = [embed(c)[0] for c in clips]  # (tokens, 64) for each clip
    packed, mask = spacetime.pack(sets)
    print("tokens per clip:", [len(s) for s in sets], "packed:", tuple(packed.shape))
    print(f"mask: {int(mask.sum())} of {mask.numel()} pairs allowed")
    out = layer(packed, mask)[0].split([len(s) for s in sets])
    for i, s in enumerate(sets):
        alone = layer(s[None])[0]
        print(f"clip {i}: max |packed - alone| = {(out[i] - alone).abs().max():.1e}")
