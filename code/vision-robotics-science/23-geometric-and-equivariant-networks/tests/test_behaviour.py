"""The chapter's machinery without trained models: the energy and its forces, the rotations,
the symmetry of each architecture at random weights, the canonical frame and the mirror."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import canon  # noqa: E402
import equitests  # noqa: E402
import mol3d  # noqa: E402
import nets3d  # noqa: E402
from lab import molgraphs  # noqa: E402

TYPES, POS, ENERGY, FORCES = mol3d.sample(20, 3, per=5)


def test_energy_is_the_library_s_and_forces_its_gradient():
    g = molgraphs.make_molecule(3 * 1_000_003, n_atoms=8)
    assert abs(float(ENERGY[0]) - molgraphs.pair_energy(g.atoms, POS[0].double().numpy())) < 1e-4
    step, k = 1e-4, (0, 1)
    shifted = POS.double().clone()
    shifted[0, k[0], k[1]] += step
    up = mol3d.energy_and_forces(TYPES[:1], shifted[:1])[0]
    shifted[0, k[0], k[1]] -= 2 * step
    down = mol3d.energy_and_forces(TYPES[:1], shifted[:1])[0]
    assert abs(float(-(up - down) / (2 * step)) - float(FORCES[0, 0, 1])) < 1e-3
    assert float(FORCES.sum(1).abs().max()) < 1e-4


def test_rotations_are_rotations():
    for k in (4, 24):
        r = nets3d.fixed_rotations(k)
        assert len(r) == k and torch.allclose(torch.det(r), torch.ones(k))
        assert torch.allclose(r @ r.transpose(1, 2), torch.eye(3).expand(k, 3, 3))
    q = mol3d.rotation(np.random.default_rng(0))
    assert abs(float(torch.det(q)) - 1) < 1e-5


def test_symmetry_of_each_architecture_at_random_weights():
    torch.manual_seed(0)
    with torch.no_grad():
        assert equitests.invariance_gap(nets3d.DistanceNet(), TYPES, POS) < 1e-4
        egnn = nets3d.EGNN()
        assert equitests.invariance_gap(egnn, TYPES, POS) < 1e-4
        moved = equitests.equivariance_gap(lambda t, p: egnn.coordinates(t, p)[1], TYPES, POS,
                                           moves_with=True)
        assert moved < 1e-4
        assert equitests.invariance_gap(nets3d.EGNN(leak=True), TYPES, POS) > 1e-3
        assert equitests.invariance_gap(nets3d.MLP(), TYPES, POS) > 1e-3
    net = nets3d.DistanceNet()
    gap = equitests.equivariance_gap(lambda t, p: nets3d.forces(net, t, p).detach(), TYPES, POS)
    assert gap < 1e-4


def test_mirror():
    mirrored = POS * torch.tensor([-1.0, 1.0, 1.0])
    assert torch.equal(mol3d.handedness(mirrored), -mol3d.handedness(POS))
    assert torch.allclose(nets3d.signed_volume(mirrored), -nets3d.signed_volume(POS), atol=1e-5)
    torch.manual_seed(0)
    with torch.no_grad():
        net = nets3d.DistanceNet()
        assert torch.allclose(net(TYPES, mirrored), net(TYPES, POS), atol=1e-4)


def test_canonical_frame():
    f = canon.frame(POS)
    assert torch.allclose(torch.det(f), torch.ones(len(POS)), atol=1e-4)
    r = mol3d.rotation(np.random.default_rng(1))
    assert torch.allclose(canon.canonical(POS @ r.T + 1.0), canon.canonical(POS), atol=1e-3)
