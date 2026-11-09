import torch

ATOMS = torch.linspace(-10.0, 10.0, 51)
LOW, HIGH, STEP = -10.0, 10.0, 0.4
GAMMA = 0.9


def project(probs, r, gamma):
    """Move each atom z_j to r + gamma z_j, clip to the support, and split its mass between the two neighbours."""
    moved = (r[:, None] + gamma * ATOMS[None, :]).clamp(LOW, HIGH)
    b = (moved - LOW) / STEP
    lower, upper = b.floor().long(), b.ceil().long()
    out = torch.zeros_like(probs)
    out.scatter_add_(1, lower, probs * (upper - b))
    out.scatter_add_(1, upper, probs * (b - lower))
    return out


probs = torch.softmax(torch.randn(4, 51, generator=torch.Generator().manual_seed(0)), dim=1)
for r, gamma in ((0.3, 0.9), (0.0, 0.9), (0.0, 1.0), (0.4, 1.0)):
    total = project(probs, torch.full((4,), r), gamma).sum(dim=1)
    print(f"r = {r}, gamma = {gamma}: mass after projection " + " ".join(f"{float(m):.3f}" for m in total))
