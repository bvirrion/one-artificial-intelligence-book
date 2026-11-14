import torch
from toy import Toy, train


def best_of(n, m, sparsity, replicas=8):
    """Train `replicas` models from different starts; return the lowest-loss W and how many
    of them stored as many features as it."""
    model = Toy(instances=replicas, n=n, m=m, seed=1)
    loss = train(model, sparsity, 1.0)
    stored = (model.W.detach().norm(dim=1) > 0.5).sum(1)
    best = loss.argmin()
    return model.W.detach()[best], (stored == stored[best]).sum().item(), loss[best].item()


for s in (0.5, 0.99):
    W, same, loss = best_of(5, 2, s)  # five equally important features in a plane
    angles = torch.rad2deg(torch.atan2(W[1], W[0]))[W.norm(dim=0) > 0.5].sort().values
    gaps = torch.diff(torch.cat([angles, angles[:1] + 360]))
    print(f"5 in 2, sparsity {s:.2f}: {len(angles)} stored (in {same} of 8 starts), loss "
          f"{loss:.4f}, gaps (degrees): " + " ".join(f"{v:.0f}" for v in gaps))
for s in (0.5, 0.99):
    W, same, loss = best_of(2, 1, s)  # two features on a line
    print(f"2 in 1, sparsity {s:.2f}: W = " + " ".join(f"{v:5.2f}" for v in W[0])
          + f" (in {same} of 8 starts), loss {loss:.4f}")
