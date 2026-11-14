import torch
from copier import copier

model, _ = copier()
d, dh = model.cfg.d, model.cfg.head_d


def weights(block, j):
    """Head j's W_Q, W_K, W_V (dh, d), reading the norm's output, and W_O (d, dh)."""
    att, gain = model.blocks[block].attention, model.blocks[block].norm1.weight.detach()
    rows = slice(j * dh, (j + 1) * dh)
    read = torch.diag(gain) @ (torch.eye(d) - 1 / d)  # the norm without its scale
    return [w.weight.detach()[rows] @ read for w in (att.query, att.key, att.value)] + [
        att.out.weight.detach()[:, rows]]


def composition(a, b):
    return (torch.linalg.matrix_norm(a @ b) / torch.linalg.matrix_norm(a)
            / torch.linalg.matrix_norm(b)).item()


print("block-1 head <- block-0 head   K-composition   Q-composition   V-composition")
for j2 in range(2):
    q, k, v, o = weights(1, j2)
    qk, ov2 = q.T @ k, o @ v  # (d, d): x_query^T qk x_key, and what the head writes
    for j1 in range(2):
        _, _, v1, o1 = weights(0, j1)
        ov1 = o1 @ v1  # what head 0.j1 writes into the stream
        print(f"head.1.{j2} <- head.0.{j1}  {composition(qk, ov1):19.3f}   "
              f"{composition(qk.T, ov1):13.3f}   {composition(ov2, ov1):13.3f}")
g = torch.Generator().manual_seed(0)
rand = [composition(torch.randn(d, dh, generator=g) @ torch.randn(dh, d, generator=g),
                    torch.randn(d, dh, generator=g) @ torch.randn(dh, d, generator=g))
        for _ in range(200)]
rand = torch.tensor(rand)
print(f"random matrices of these shapes: {rand.mean():.3f} +- {rand.std():.3f} (200 draws)")
