"""Exercise 1: the accountant's epsilon at noise 2 for longer training and other batch sizes."""
import _path  # noqa: F401
from lab.dp import records_epsilon
from project import DELTA, SECRETS

for epochs in (4, 8, 16, 32, 64):
    cells = "  ".join(f"batch {b}: {records_epsilon(2.0, epochs, SECRETS, batch=b, delta=DELTA):6.2f}"
                      for b in (64, 128, 256))
    print(f"{epochs:2} epochs  {cells}")
