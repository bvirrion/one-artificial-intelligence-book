"""What the latent knows: least-squares maps from the encoder's latent to the cosine and sine
of the angle and to the speed, fitted on 100 episodes and scored on 20 others."""
import pendpix
from models import trained_world
from probing import probe

r2 = probe(trained_world("deterministic"), pendpix.record(n=100, seed=2),
           pendpix.record(n=20, seed=1))
print("R^2 of a linear probe: cos {:.3f}, sin {:.3f}, speed {:.3f}".format(*r2))
