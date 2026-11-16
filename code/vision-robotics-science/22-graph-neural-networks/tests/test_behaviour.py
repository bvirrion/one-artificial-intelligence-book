"""The chapter's layers without training: aggregation, renumbering, the GCN's weights, the
Weisfeiler-Lehman limit, neighbour sampling and the tree task."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import gnn  # noqa: E402
from lab import molgraphs as mg  # noqa: E402

PATH = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])                 # a - b - c, both directions


def test_aggregators_on_a_path():
    h = torch.tensor([[1.0], [2.0], [3.0]])
    assert gnn.aggregate(h, PATH, 3, "sum").ravel().tolist() == [2.0, 4.0, 2.0]
    assert gnn.aggregate(h, PATH, 3, "mean").ravel().tolist() == [2.0, 2.0, 2.0]
    assert gnn.aggregate(h, PATH, 3, "max").ravel().tolist() == [2.0, 3.0, 2.0]
    alone = torch.tensor([[0], [1]])
    assert gnn.aggregate(h, alone, 3, "max").ravel().tolist() == [0.0, 1.0, 0.0]


def test_gcn_weights_on_a_path():
    e, w = gnn.gcn_weights(PATH, 3)
    got = {(int(a), int(b)): round(float(x), 4) for a, b, x in zip(*e, w, strict=True)}
    assert got[(0, 1)] == round(1 / np.sqrt(6), 4) and got[(1, 1)] == round(1 / 3, 4)
    assert got[(0, 0)] == 0.5


def test_renumbering_renumbers_the_outputs():
    torch.manual_seed(0)
    g = mg.make_molecule(118)
    order = np.random.default_rng(1).permutation(g.n)
    for kind in ("mp", "gcn"):
        net = gnn.Net(kind, mg.FEATURES, 16, 1, layers=3, pool=None)
        x, e, _ = mg.batch([g])
        xp, ep, _ = mg.batch([mg.permute(g, order)])
        with torch.no_grad():
            assert torch.allclose(net(x, e)[order], net(xp, ep), atol=1e-5)


def test_two_triangles_look_like_a_hexagon():
    ring = mg.Graph(["C"] * 6, [(k, (k + 1) % 6, 1) if k < 5 else (0, 5, 1) for k in range(6)])
    two = mg.Graph(["C"] * 6, [(0, 1, 1), (1, 2, 1), (0, 2, 1), (3, 4, 1), (4, 5, 1), (3, 5, 1)])
    torch.manual_seed(0)
    net = gnn.Net("mp", mg.FEATURES, 16, 1, layers=3)
    graphs = [ring, two]
    x, e, index = mg.batch(graphs)
    with torch.no_grad():
        out = net(x, e, index, 2)
    assert torch.allclose(out[0], out[1])


def test_sampling_bounds_the_batch():
    x, edges, label, known, rest = gnn.communities(n=600, labelled=20)
    assert len(known) == 60 and len(set(known) & set(rest)) == 0
    sample, rng = gnn.sampler(edges, len(x)), np.random.default_rng(0)
    nodes, e, at = gnn.subgraph(sample, known[:10], (3, 3), rng)
    assert len(nodes) <= 10 * (1 + 3 + 9) and np.array_equal(nodes[at], known[:10])
    assert e.max() < len(nodes)


def test_the_tree_task_has_one_answer():
    x, e, asked, roots = gnn.trees(4, depth=3, seed=0)
    assert x.shape == (4 * 15, 16) and e.shape == (2, 2 * 4 * 14)
    for t in range(4):
        tree = x[t * 15:(t + 1) * 15]
        key = int(tree[0, :8].argmax())
        leaf = [k for k in range(7, 15) if tree[k, key] == 1]
        assert len(leaf) == 1 and int(tree[leaf[0], 8:].argmax()) == int(asked[t])
    assert list(roots) == [0, 15, 30, 45]
