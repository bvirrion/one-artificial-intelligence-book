"""Exercise 4 and the weekend problem: the MLP trained on 10,000 conformers, each turned by one
of k fixed rotations (k = 1, 4, 24, then a fresh random one), and its change under random
rotations of the test molecules."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import equitests  # noqa: E402
import mol3d  # noqa: E402
import nets3d  # noqa: E402
import torch  # noqa: E402

types, pos, energy, _ = mol3d.sample(500, 1)
for k in (1, 4, 24, "random"):
    if k == 1:
        model = nets3d.train("mlp", 10_000)                         # s02's model
    else:
        model = nets3d.train("mlp", 10_000, augment=(k == "random"),
                             rotations=None if k == "random" else k)
    with torch.no_grad():
        change = equitests.rotation_change(model, types, pos)
        error = (model(types, pos) - energy).abs().mean()
    print(f"rotations {str(k):>6s}: test error {error:.3f}, change under rotation {change:.3f}")
