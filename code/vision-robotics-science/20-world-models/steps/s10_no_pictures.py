"""Without a decoder: the transition predicts the encoder's next latent, which is held fixed
in the loss (cached). How spread the latents are, and what a probe can read from them, for
an encoder never trained, then the model, then the same with a term that keeps every latent
dimension's spread at least 1."""
import models
import pendpix
import torch
from models import trained_world
from probing import latents, probe

train, test = pendpix.record(n=100, seed=2), pendpix.record(n=20, seed=1)
torch.manual_seed(0)
untrained = models.World("latent")
r2 = probe(untrained, train, test)
print(f"untrained encoder: latent spread {latents(untrained, test).std(0).mean():.4f}, probe "
      f"R^2 cos {r2[0]:.2f} sin {r2[1]:.2f} speed {r2[2]:.2f}")
for kind in ("latent", "variance"):
    world = trained_world(kind)
    spread = latents(world, test).std(0).mean()
    r2 = probe(world, train, test)
    print(f"{kind:8s}: prediction loss {world.report['terms']['prediction']:.5f}, "
          f"latent spread {spread:.4f}, probe R^2 cos {r2[0]:.2f} sin {r2[1]:.2f} "
          f"speed {r2[2]:.2f}")
