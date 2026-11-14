"""Weekend problem: the sparsity at which a sixth feature is first stored (n = 20, m = 5,
importance 0.9^i), on a grid of sparsities, keeping the best of four starts at each."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from toy import Toy, train  # noqa: E402

sparsity = torch.arange(0.0, 0.61, 0.05)
starts = 4
for seed in (0, 1):
    model = Toy(instances=len(sparsity) * starts, n=20, m=5, seed=seed)
    each_sparsity = sparsity.repeat_interleave(starts)  # four starts per sparsity
    loss = train(model, each_sparsity, 0.9 ** torch.arange(20.0), seed=seed)
    norms = model.W.detach().norm(dim=1).reshape(len(sparsity), starts, 20)
    loss = loss.reshape(len(sparsity), starts)
    best = loss.argmin(1)
    print(f"seed {seed}: sparsity, stored by each start, by the best, its loss, norms of 3-7")
    kept = []
    for i, s in enumerate(sparsity.tolist()):
        each = (norms[i] > 0.5).sum(1).tolist()
        nr = norms[i, best[i]]
        kept.append((nr > 0.5).sum().item())
        print(f"  {s:4.2f}  {each}  {kept[-1]:2d}  {loss[i].min():.4f}   "
              + " ".join(f"{v:.2f}" for v in nr[3:8]))
    first = min(i for i in range(len(kept)) if all(k > 5 for k in kept[i:]))
    print(f"seed {seed}: six or more stored at every sparsity from {sparsity[first]:.2f}")
