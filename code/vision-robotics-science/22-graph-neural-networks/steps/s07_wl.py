"""The limit of message passing: a ring of six carbons, and two rings of three. Every atom of
both has the same features and two neighbours like itself, so every message-passing
network gives both the same atoms and the same molecule. The Weisfeiler-Lehman test, which
recolours each node by its colour and its neighbours' colours, cannot tell them apart
either."""
from collections import Counter

import gnn
import numpy as np
import torch
from lab import molgraphs

six = molgraphs.Graph(["C"] * 6, [(i, (i + 1) % 6, 1) for i in range(6)])
two = molgraphs.Graph(["C"] * 6, [(0, 1, 1), (1, 2, 1), (0, 2, 1), (3, 4, 1), (4, 5, 1),
                                  (3, 5, 1)])
torch.manual_seed(0)
net = gnn.Net("mp", molgraphs.FEATURES, 16, 4, layers=3)
for name, g in (("one ring of six", six), ("two rings of three", two)):
    f = molgraphs.features(g)
    print(f"{name}: {len(np.unique(f, axis=0))} kind of atom, {f[0, 4]:.0f} neighbours each")
    out = gnn.predict_all(net, [g])[0]
    print("  the network's four outputs:", " ".join(f"{v:.4f}" for v in out))


def wl(g, rounds=3):
    colour = {i: "C" for i in range(g.n)}
    near = {i: [] for i in range(g.n)}
    for a, b, _ in g.bonds:
        near[a].append(b)
        near[b].append(a)
    for _ in range(rounds):
        colour = {i: hash((colour[i], tuple(sorted(colour[j] for j in near[i]))))
                  for i in range(g.n)}
    return Counter(colour.values())


print(f"Weisfeiler-Lehman colour counts equal after 3 rounds: {wl(six) == wl(two)}")
