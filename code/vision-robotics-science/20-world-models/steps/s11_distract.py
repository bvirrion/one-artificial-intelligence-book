"""Grey squares drifting behind the rod. The model that rebuilds pictures, and the one that
only predicts its latents, each trained on such pictures (cached): what a probe can read from
their latents, and the planner's swing-up through each."""
import numpy as np
import pendpix
import plan
from models import trained_world
from probing import probe

train = pendpix.record(n=100, seed=2, distract=True)
test = pendpix.record(n=20, seed=1, distract=True)
for kind in ("deterministic", "variance"):
    world = trained_world(kind, distract=True)
    r2 = probe(world, train, test)
    returns = plan.swing_up(world, distract=True)
    print(f"{kind:13s}: probe R^2 cos {r2[0]:.2f} sin {r2[1]:.2f} speed {r2[2]:.2f}; "
          f"swing-up {np.mean(returns):7.1f}")
