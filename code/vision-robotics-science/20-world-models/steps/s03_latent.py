"""A world model in a latent space of 16 numbers (cached): an encoder of two pictures, a GRU
transition driven by the torque, a decoder and a reward head. Its pictures 1, 5, 10 and 20
steps ahead, imagined in the latent space and decoded."""
import metrics
import models
import pendpix
from ahead import ahead

world = models.trained_world("deterministic")
print({k: round(v, 3) for k, v in world.report["terms"].items()},
      f"{world.report['seconds'] / 60:.0f} min")
predicted, true = ahead(world, pendpix.record(n=20, seed=1))
for k in (1, 5, 10, 20):
    err = metrics.error(predicted[:, k - 1], true[:, k - 1])
    print(f"{k:2d} steps ahead: error {err:.4f}, "
          f"sharpness {metrics.sharpness(predicted[:, k - 1]):.2f}")
