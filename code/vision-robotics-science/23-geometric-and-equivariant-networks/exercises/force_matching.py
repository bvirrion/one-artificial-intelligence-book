"""Exercise 7: training on forces as well as energies. The distance network on 100 conformers,
by energies alone and by energies plus forces, tested on both."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import mol3d  # noqa: E402
import nets3d  # noqa: E402
import torch  # noqa: E402

types, pos, energy, forces = mol3d.sample(500, 1)
for weight in (0.0, 1.0):
    model = nets3d.train("distance", 100, force_weight=weight)
    predicted = nets3d.forces(model, types, pos).detach()
    with torch.no_grad():
        error = (model(types, pos) - energy).abs().mean()
    print(f"force weight {weight}: energy error {error:.3f}, force error "
          f"{(predicted - forces).norm(dim=-1).mean():.3f} per atom")
