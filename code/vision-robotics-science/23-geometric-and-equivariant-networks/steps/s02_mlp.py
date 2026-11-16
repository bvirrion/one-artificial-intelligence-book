"""An MLP on the 24 coordinates and the atoms' types, trained on 10,000 conformers in the
orientation the generator gave them; then the same test molecules turned by 90 degrees."""
import mol3d
import nets3d
import torch

types, pos, energy, _ = mol3d.sample(500, 1)
mlp = nets3d.train("mlp", 10_000)
turn = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90 deg. about z
with torch.no_grad():
    before, after = mlp(types, pos), mlp(types, pos @ turn.T)
truth, _ = mol3d.energy_and_forces(types, pos @ turn.T)
print(f"test error {(before - energy).abs().mean():.3f}; always the mean "
      f"{(energy.mean() - energy).abs().mean():.3f}")
print(f"turned 90 degrees: test error {(after - energy).abs().mean():.3f}")
print(f"the same molecules, two orientations: the MLP's energies differ by "
      f"{(after - before).abs().mean():.3f} on average,")
print(f"  the true ones by {(truth - energy.double()).abs().max():.1e}")
