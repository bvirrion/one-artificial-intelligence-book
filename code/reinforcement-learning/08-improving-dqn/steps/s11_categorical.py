import numpy as np
import torch

ATOMS = torch.linspace(-10.0, 10.0, 51)
LOW, HIGH, STEP = -10.0, 10.0, 0.4
GAMMA = 0.9


def project(probs, r, gamma):
    """Move each atom z_j to r + gamma z_j, clip to the support, and split its mass between the two neighbours."""
    moved = (r[:, None] + gamma * ATOMS[None, :]).clamp(LOW, HIGH)
    b = (moved - LOW) / STEP
    lower, upper = b.floor().long(), b.ceil().long()
    lower[(upper > 0) & (lower == upper)] -= 1
    upper[(lower < 50) & (lower == upper)] += 1
    out = torch.zeros_like(probs)
    out.scatter_add_(1, lower, probs * (upper - b))
    out.scatter_add_(1, upper, probs * (b - lower))
    return out


def learn(seed, updates=3000):
    """Two states: s0 moves to s1 with reward 0; s1 ends with -5 or +5, half and half."""
    rng = np.random.default_rng(seed)
    logits = torch.zeros(2, 51, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.01)
    for _ in range(updates):
        r_end = torch.as_tensor(rng.choice([-5.0, 5.0], size=16), dtype=torch.float32)
        with torch.no_grad():
            next_probs = torch.softmax(logits[1], dim=0).expand(16, 51)
            target0 = project(next_probs, torch.zeros(16), GAMMA)
            target1 = project(torch.ones(16, 51) / 51, r_end, 0.0)
        logp = torch.log_softmax(logits, dim=1)
        loss = -(target0 * logp[0]).sum(dim=1).mean() - (target1 * logp[1]).sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.softmax(logits, dim=1).detach()


probs = learn(0)
mean = float((probs[0] * ATOMS).sum())
print(f"s0: mean {mean:.3f} (true 0); mass on atoms with z < 0: {float(probs[0][ATOMS < 0].sum()):.3f}")
for z, p in zip(ATOMS.tolist(), probs[0].tolist(), strict=True):
    if p > 0.01:
        print(f"   z = {z:5.1f}: {p:.3f}")
print("the true return from s0 is -4.5 or +4.5, half and half")
