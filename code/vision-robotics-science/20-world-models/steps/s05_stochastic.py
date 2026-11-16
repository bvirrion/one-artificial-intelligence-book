"""The latent drawn from a Gaussian whose mean and spread the encoder gives, with a KL term to
the transition's own Gaussian, the shape of PlaNet's model (cached). Its pictures ahead, as in
s03, from the means of the imagined latents."""
import metrics
import models
import pendpix
from ahead import ahead

test = pendpix.record(n=20, seed=1)
for kind in ("deterministic", "stochastic"):
    world = models.trained_world(kind)
    predicted, true = ahead(world, test)
    errors = [metrics.error(predicted[:, k - 1], true[:, k - 1]) for k in (1, 5, 10, 20)]
    print(f"{kind:13s}: error 1, 5, 10, 20 steps ahead "
          + ", ".join(f"{e:.4f}" for e in errors))
