"""The EGNN of Satorras, Hoogeboom and Welling: messages from the squared distance, positions
moved along the differences x_i - x_j. Its energy is tested for invariance and its updated
positions for equivariance, before and after training."""
import equitests
import mol3d
import nets3d
import torch

types, pos, energy, _ = mol3d.sample(500, 1)
torch.manual_seed(0)
for name, model in (("untrained", nets3d.EGNN()), ("trained", nets3d.train("egnn", 1_000))):
    egnn = model.model if name == "trained" else model
    with torch.no_grad():
        moved = equitests.equivariance_gap(lambda t, p, m=egnn: m.coordinates(t, p)[1],
                                           types, pos, moves_with=True)
        gap = equitests.invariance_gap(model, types, pos)
    print(f"{name:9s}: updated positions, equivariance gap {moved:.1e}; energy, invariance "
          f"gap {gap:.1e}")
with torch.no_grad():
    error = (model(types, pos) - energy).abs().mean()
print(f"test error after 1,000 conformers {error:.3f}")
