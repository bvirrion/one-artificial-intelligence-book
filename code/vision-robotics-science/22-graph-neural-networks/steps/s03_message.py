"""Message passing: each atom sums its neighbours' vectors, along the bonds, and mixes the
sum with its own. Renumbered atoms give renumbered atom outputs and the same molecule
output; three layers trained on the gap."""
import gnn
import numpy as np
import torch
from lab import molgraphs

torch.manual_seed(0)
net = gnn.Net("mp", molgraphs.FEATURES, 64, 1, layers=3)
g = molgraphs.make_molecule(118)
order = np.random.default_rng(0).permutation(g.n)
h = molgraphs.permute(g, order)
with torch.no_grad():
    nodes_g = net.embed(torch.from_numpy(molgraphs.features(g)), molgraphs.batch([g])[1])
    nodes_h = net.embed(torch.from_numpy(molgraphs.features(h)), molgraphs.batch([h])[1])
gap = (nodes_g[order] - nodes_h).abs().max()
print(f"atom outputs, renumbered back: largest difference {gap:.1e}")
print(f"molecule outputs: {gnn.predict(net, [g])[0]:.6f} and {gnn.predict(net, [h])[0]:.6f}")
train, y = molgraphs.make_dataset(2000, 0)
test, y_test = molgraphs.make_dataset(500, 1)
gnn.fit(net, train, y, steps=2000)
rng = np.random.default_rng(0)
shuffled = [molgraphs.permute(m, rng.permutation(m.n)) for m in test]
a, b = gnn.predict(net, test), gnn.predict(net, shuffled)
print(f"trained, test error {np.abs(a - y_test).mean():.3f}; renumbered "
      f"{np.abs(b - y_test).mean():.3f}; largest change {np.abs(a - b).max():.1e}")
