"""A tubelet embedding: a linear map of each tubelet, or a strided 3D convolution."""
import torch
from lab import spacetime

torch.manual_seed(0)
x = torch.randn(2, 8, 3, 16, 16)
embed = spacetime.TubeletEmbed(3, 64, t=2, p=4)
linear = torch.nn.Linear(3 * 2 * 4 * 4, 64)
with torch.no_grad():  # the same weights, flattened in the order tubelets() uses: C, t, p, p
    linear.weight.copy_(embed.proj.weight.reshape(64, -1))
    linear.bias.copy_(embed.proj.bias)
a, b = embed(x), linear(spacetime.tubelets(x, 2, 4))
print("tokens", tuple(a.shape), "max |conv3d - linear| =", f"{(a - b).abs().max():.1e}")
print("parameters:", sum(p.numel() for p in embed.parameters()))
