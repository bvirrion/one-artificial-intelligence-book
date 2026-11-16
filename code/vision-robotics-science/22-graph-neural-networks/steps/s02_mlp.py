"""An MLP on each molecule's atoms in a fixed order, padded to 15: trained to predict the
Hueckel gap, then shown the same test molecules with their atoms numbered another way."""
import numpy as np
import torch
from lab import molgraphs
from torch import nn


def padded(graphs):
    out = np.zeros((len(graphs), 15 * molgraphs.FEATURES), np.float32)
    for k, g in enumerate(graphs):
        f = molgraphs.features(g).ravel()
        out[k, :len(f)] = f
    return torch.from_numpy(out)


train, y = molgraphs.make_dataset(2000, 0)
test, y_test = molgraphs.make_dataset(500, 1)
torch.manual_seed(0)
mlp = nn.Sequential(nn.Linear(15 * molgraphs.FEATURES, 128), nn.ReLU(),
                    nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
x, t = padded(train), torch.tensor(y).float()
for _ in range(1500):
    loss = ((mlp(x)[:, 0] - t) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
rng = np.random.default_rng(0)
shuffled = [molgraphs.permute(g, rng.permutation(g.n)) for g in test]
with torch.no_grad():
    a, b = mlp(padded(test))[:, 0].numpy(), mlp(padded(shuffled))[:, 0].numpy()
print(f"test error, atoms as generated: {np.abs(a - y_test).mean():.3f}; renumbered: "
      f"{np.abs(b - y_test).mean():.3f}; always the mean: "
      f"{np.abs(y_test - y.mean()).mean():.3f}")
print(f"the same molecule, two numberings: answers differ by {np.abs(a - b).mean():.3f} "
      f"on average, at most {np.abs(a - b).max():.3f}")
print(f"molecule 0: gap {y_test[0]:.3f}; the MLP says {a[0]:.3f}, then {b[0]:.3f}")
