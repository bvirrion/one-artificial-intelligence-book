"""Ch. 23's data: molecules of 8 heavy atoms from lab.molgraphs, each relaxed once and then
shaken into several conformers, with the exact pair energy of lab.molgraphs and its forces.

    sample(n, seed, per=10, jitter=0.15) -> types (n, 8) int64, pos (n, 8, 3) float32,
        energy (n,) float32, forces (n, 8, 3) float32; conformers of n // per molecules
    energy_and_forces(types, pos) -> torch (B,), (B, 8, 3): the same energy, in torch
    rotation(rng) -> a random 3 x 3 rotation (determinant +1)
    handedness(pos) -> +1 or -1 per molecule: the sign of the volume of atoms 0 to 3
"""
import numpy as np
import torch
from lab import molgraphs

ATOMS = 8


def energy_and_forces(types, pos):
    """lab.molgraphs.pair_energy for a batch, differentiable: wells of depth 1 between like
    elements and 0.8 between unlike ones; forces are minus its gradient."""
    pos = torch.as_tensor(pos, dtype=torch.float64).clone().requires_grad_(True)
    types = torch.as_tensor(types)
    r = (pos[:, :, None] - pos[:, None]).norm(dim=-1)
    i, j = torch.triu_indices(ATOMS, ATOMS, 1)
    depth = torch.where(types[:, i] == types[:, j], 1.0, 0.8).double()
    well = depth * (1 - torch.exp(-1.5 * (r[:, i, j] - 1.5))) ** 2 - depth
    energy = well.sum(1)
    (grad,) = torch.autograd.grad(energy.sum(), pos)
    return energy.detach(), -grad


def sample(n, seed, per=10, jitter=0.15):
    graphs = [molgraphs.make_molecule(seed * 1_000_003 + k, n_atoms=ATOMS)
              for k in range(-(-n // per))]
    rng = np.random.default_rng([seed, 23])
    types, pos = [], []
    for k in range(n):
        g = graphs[k // per]
        types.append([molgraphs.ELEMENTS.index(a) for a in g.atoms])
        x = g.positions + rng.normal(0, jitter, (ATOMS, 3))
        pos.append(x - x.mean(0))
    types, pos = torch.tensor(types), torch.tensor(np.array(pos))
    energy, forces = energy_and_forces(types, pos)
    return types, pos.float(), energy.float(), forces.float()


def rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return torch.tensor(q, dtype=torch.float32)


def handedness(pos):
    a, b, c = pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0], pos[:, 3] - pos[:, 0]
    return torch.sign((torch.linalg.cross(a, b) * c).sum(-1))
