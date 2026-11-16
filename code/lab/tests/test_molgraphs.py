"""Generated molecule graphs: they obey their valences, renumbering changes nothing a molecule
has, and the properties are the functions they claim to be."""
import numpy as np
import torch
from lab import molgraphs as mg


def test_a_seed_draws_the_same_molecule():
    a, b = mg.make_molecule(118), mg.make_molecule(118)
    assert list(a.atoms) == list(b.atoms) and np.array_equal(a.bonds, b.bonds)
    assert np.allclose(a.positions, b.positions)
    graphs, y = mg.make_dataset(4, seed=3)
    assert np.array_equal(graphs[2].bonds, mg.make_molecule(3 * 1_000_003 + 2).bonds)
    assert y[2] == mg.huckel_gap(graphs[2])


def test_valences_and_bonding_rules():
    for g in mg.make_dataset(200, seed=0)[0]:
        assert g.atoms[0] == "C" and 1 <= g.n <= 15
        assert np.all(mg.hydrogens(g) >= 0)
        for a, b, order in g.bonds:
            assert a < b and order in (1, 2) and "C" in (g.atoms[a], g.atoms[b])
        assert mg.ring_count(g) >= 0
        d = mg._distances(g.n, g.bonds)
        assert d.max() <= g.n                                    # connected


def test_features():
    g = mg.make_molecule(118)
    f = mg.features(g)
    assert f.shape == (g.n, mg.FEATURES) and f.dtype == np.float32
    assert np.all(f[:, :3].sum(1) == 1) and np.all(f[:, 6] == 1)
    assert np.array_equal(f[:, 3], mg.hydrogens(g)) and np.array_equal(f[:, 4], mg.degree(g))
    assert f[:, 5].sum() == 5                                    # its one ring has five atoms


def test_renumbering_keeps_the_molecule():
    g = mg.make_molecule(118)
    order = np.random.default_rng(0).permutation(g.n)
    h = mg.permute(g, order)
    assert np.allclose(mg.features(h), mg.features(g)[order])
    assert abs(mg.huckel_gap(h) - mg.huckel_gap(g)) < 1e-12 and mg.ring_count(h) == mg.ring_count(g)
    assert np.allclose(h.positions, g.positions[order])
    assert abs(mg.pair_energy(h.atoms, h.positions) - mg.pair_energy(g.atoms, g.positions)) < 1e-9


def test_relaxed_bond_lengths():
    g = mg.make_molecule(5)
    r = np.linalg.norm(g.positions[g.bonds[:, 0]] - g.positions[g.bonds[:, 1]], axis=1)
    assert np.all(np.abs(r - np.where(g.bonds[:, 2] == 2, 1.34, 1.5)) < 0.2)


def test_huckel_gap_of_known_chains():
    ethylene = mg.Graph(["C", "C"], [(0, 1, 2)])
    assert abs(mg.huckel_gap(ethylene) - 2.0) < 1e-12           # levels -1 and 1
    butadiene = mg.Graph(["C"] * 4, [(0, 1, 1), (1, 2, 1), (2, 3, 1)])
    assert abs(mg.huckel_gap(butadiene) - (2 * np.cos(2 * np.pi / 5) - 2 * np.cos(3 * np.pi / 5))) < 1e-9


def test_pair_energy_ignores_rotation_and_translation():
    g = mg.make_molecule(9)
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    moved = g.positions @ rot.T + np.array([1.0, -2.0, 0.5])
    assert abs(mg.pair_energy(g.atoms, moved) - mg.pair_energy(g.atoms, g.positions)) < 1e-9


def test_batch_and_scatter_sum():
    graphs = [mg.make_molecule(s) for s in (1, 2, 3)]
    x, e, index = mg.batch(graphs)
    assert x.shape == (sum(g.n for g in graphs), mg.FEATURES)
    assert e.shape[1] == 2 * sum(len(g.bonds) for g in graphs)
    assert torch.equal(torch.bincount(index), torch.tensor([g.n for g in graphs]))
    sums = mg.scatter_sum(x, index, 3)
    assert torch.allclose(sums[1], torch.from_numpy(mg.features(graphs[1])).sum(0))
