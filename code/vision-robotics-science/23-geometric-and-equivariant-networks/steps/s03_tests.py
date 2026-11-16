"""The two tests of the chapter, run on the true energy, its forces and the MLP: rotate and
move each molecule four times at random, and compare."""
import equitests
import mol3d
import nets3d
import torch

types, pos, energy, _ = mol3d.sample(500, 1)
mlp = nets3d.train("mlp", 10_000)


def true_energy(t, p):
    return mol3d.energy_and_forces(t, p)[0].float()


def true_forces(t, p):
    return mol3d.energy_and_forces(t, p)[1].float()


print(f"true energy, invariance gap {equitests.invariance_gap(true_energy, types, pos):.1e}")
gap = equitests.equivariance_gap(true_forces, types, pos)
print(f"true forces, equivariance gap {gap:.1e}")
with torch.no_grad():
    gap = equitests.invariance_gap(mlp, types, pos)
print(f"MLP energy, invariance gap {gap:.1f}")
mlp_forces = equitests.equivariance_gap(lambda t, p: nets3d.forces(mlp, t, p), types, pos)
print(f"MLP forces, equivariance gap {mlp_forces:.1f}")
