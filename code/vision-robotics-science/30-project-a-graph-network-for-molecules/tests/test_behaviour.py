"""Chapter 30's pieces on small hand-made molecules, so that no test needs the QM9 table:
rings and scaffolds, the fingerprint and the network under renumbering, the network with
distances under rotation, the edges, and the acceptance test."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import accept  # noqa: E402
import molnet  # noqa: E402
import qm9  # noqa: E402


def ring_with_tail(order=None):
    """Six carbons in a ring, a methyl carbon and an oxygen on a chain off it."""
    angle = np.arange(6) * np.pi / 3
    pos = np.c_[1.4 * np.cos(angle), 1.4 * np.sin(angle), np.zeros(6)]    # no pair at 3.0
    pos = np.r_[pos, [[2.9, 0, 0], [4.2, 0.6, 0]]]
    atoms = ["C"] * 7 + ["O"]
    bonds = [(k, (k + 1) % 6, 1) for k in range(6)] + [(0, 6, 1), (6, 7, 1)]
    h = [1, 2, 2, 2, 2, 2, 2, 1]
    if order is not None:                      # renumber: new atom j is old atom order[j]
        where = {old: new for new, old in enumerate(order)}
        atoms, h, pos = [atoms[i] for i in order], [h[i] for i in order], pos[order]
        bonds = [(min(where[a], where[b]), max(where[a], where[b]), o) for a, b, o in bonds]
    return qm9.Mol(tuple(atoms), np.array(h), np.array(sorted(bonds)), pos, 7.0, "")


def chain():
    pos = np.array([[0, 0, 0], [1.5, 0, 0], [2.3, 1.2, 0.0]])
    return qm9.Mol(("C", "C", "O"), np.array([3, 2, 1]), np.array([[0, 1, 1], [1, 2, 1]]),
                   pos, 8.0, "")


def test_rings_and_ring_atoms():
    m = ring_with_tail()
    assert qm9.rings(m) == 1 and qm9.rings(chain()) == 0
    assert qm9.in_ring(m).tolist() == [True] * 6 + [False, False]


def test_scaffold_strips_chains_and_ignores_numbering():
    m = ring_with_tail()
    angle = np.arange(6) * np.pi / 3
    ring = qm9.Mol(("C",) * 6, np.full(6, 2), np.array([(k, (k + 1) % 6, 1) for k in range(5)]
                                                    + [(0, 5, 1)]),
                   np.c_[np.cos(angle), np.sin(angle), np.zeros(6)], 7.0, "")
    assert qm9.scaffold(m) == qm9.scaffold(ring) != ""
    assert qm9.scaffold(chain()) == ""
    assert qm9.scaffold(ring_with_tail([7, 3, 1, 6, 0, 5, 2, 4])) == qm9.scaffold(m)


def test_fingerprint_counts_and_renumbering():
    m = ring_with_tail()
    f = qm9.fingerprint(m)
    assert f.shape == (2060,) and f[2048:2052].tolist() == [7, 0, 1, 0]
    assert f[2048 + 4] == 14 and f[2048 + 8] == 1 and f[2048 + 9] == 6
    assert np.array_equal(f, qm9.fingerprint(ring_with_tail([7, 3, 1, 6, 0, 5, 2, 4])))


def test_edges_with_and_without_distances():
    m = ring_with_tail()
    rows, kind, _ = molnet.edge_list(m, False)
    assert len(rows) == 16 and set(kind.tolist()) == {1}
    rows, kind, length = molnet.edge_list(m, True)
    assert (kind == 0).any() and length[kind == 0].min() >= 1.4 and length.max() < 3.0
    f = molnet.edge_features(kind, length, True)
    assert f.shape == (len(kind), 4 + molnet.RBF) and np.allclose(f[:, :4].sum(1), 1)


def _net(geo):
    torch.manual_seed(0)
    net = molnet.Net(geo=geo).eval()
    net.shift, net.scale = 0.0, 1.0
    return net


def test_network_ignores_numbering_and_rotation():
    molnet._MADE.clear()        # its keys are ids: keep every molecule alive while it is used
    net = _net(False)
    first, second = ring_with_tail(), ring_with_tail([7, 3, 1, 6, 0, 5, 2, 4])
    a = molnet.predict(net, [first])
    b = molnet.predict(net, [second])
    assert np.allclose(a, b, atol=1e-5) and not np.allclose(a, molnet.predict(net, [chain()]))
    net = _net(True)
    m = ring_with_tail()
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    turned = qm9.Mol(m.atoms, m.h, m.bonds, m.pos @ q.T + 2.0, m.gap, "")
    assert np.allclose(molnet.predict(net, [m], True), molnet.predict(net, [turned], True),
                       atol=1e-4)


def test_aggregations_differ_and_handle_lonely_atoms():
    msg = torch.tensor([[1.0], [3.0]])
    dst = torch.tensor([0, 0])
    assert molnet.aggregate(msg, dst, 2, "sum")[0, 0] == 4
    assert molnet.aggregate(msg, dst, 2, "mean")[0, 0] == 2
    assert molnet.aggregate(msg, dst, 2, "max").tolist() == [[3.0], [0.0]]


def test_acceptance_needs_every_seed():
    rng = np.random.default_rng(0)
    base = np.abs(rng.normal(0, 0.3, 500))
    passed, rows = accept.acceptance(base, [base * 0.8, base * 0.85])
    assert passed and all(r[1] > 0 for r in rows)
    passed, _ = accept.acceptance(base, [base * 0.8, base * 1.0])
    assert not passed
    mean, low, high = accept.paired_interval(base, base * 0.9)
    assert low < mean < high and abs(mean - 0.1 * base.mean()) < 1e-12
