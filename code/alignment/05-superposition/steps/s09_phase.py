import torch
from toy import Toy, train

density = torch.tensor([1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01])  # 1 - sparsity
ratio = torch.logspace(-1, 1, 9)  # the extra feature's importance, 0.1 to 10
starts = 8
d, r, _ = torch.meshgrid(density, ratio, torch.zeros(starts), indexing="ij")
importance = torch.stack([torch.ones(d.numel()), r.flatten()], 1)  # feature 0 has 1
model = Toy(instances=d.numel(), n=2, m=1)  # two features, one dimension
loss = train(model, 1 - d.flatten(), importance, steps=3000)
W = model.W.detach()[:, 0].reshape(len(density), len(ratio), starts, 2).abs()
best = loss.reshape(len(density), len(ratio), starts).argmin(-1)  # keep the best start
print("density | extra importance " + " ".join(f"{v:5.2f}" for v in ratio))
for i, dens in enumerate(density):
    cells = []
    for j in range(len(ratio)):
        w0, w1 = W[i, j, best[i, j]] > 0.5
        cells.append("  sup" if w0 and w1 else " only" if w1 else "    -")
    print(f"{dens:7.2f} |                  " + " ".join(cells))
print("-: extra feature not stored; only: stored alone; sup: both stored, in superposition")
