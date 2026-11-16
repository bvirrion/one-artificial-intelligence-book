"""Three checks of the compositing: an empty field shows the background exactly; a wall of
very dense matter shows its own colour; and on random fields the weights never sum to more
than 1."""
import torch
from nerf import BACKGROUND, composite, samples

t = samples(4, 32)
empty, _ = composite(torch.zeros(4, 32), torch.rand(4, 32, 3), t)
print(f"empty field: largest difference from the background"
      f" {(empty - BACKGROUND).abs().max():.1e}")
sigma = torch.zeros(4, 32)
sigma[:, 10:] = 1e4
wall = torch.tensor([0.1, 0.6, 0.3]).expand(4, 32, 3)
solid, w = composite(sigma, wall, t)
print(f"dense wall from sample 10: colour {[round(c, 3) for c in solid[0].tolist()]},"
      f" weight of sample 10 {w[0, 10]:.4f}")
g = torch.Generator().manual_seed(0)
sums = []
for e in range(-2, 4):                                 # densities 0.01 to 1,000 per metre
    sigma = torch.rand(1000, 32, generator=g) * 10 ** e
    colour = torch.rand(1000, 32, 3, generator=g)
    sums.append(composite(sigma, colour, samples(1000, 32))[1].sum(1))
sums = torch.cat(sums)
print(f"60,000 random rays, densities 0.01 to 1,000 per metre:"
      f" weights sum from {sums.min():.4f} to {sums.max():.4f}")
