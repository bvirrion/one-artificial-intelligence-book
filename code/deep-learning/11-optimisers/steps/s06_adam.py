import torch
from torch import nn


class OurAdam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.betas, self.eps, self.t = list(params), lr, betas, eps, 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.params, self.m, self.v, strict=True):
            m.mul_(b1).add_(p.grad, alpha=1 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            m_hat, v_hat = m / (1 - b1**self.t), v / (1 - b2**self.t)
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


torch.manual_seed(0)
x, y = torch.randn(64, 10), torch.randint(0, 3, (64,))
ours = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 3))
theirs = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 3))
theirs.load_state_dict(ours.state_dict())
opt_ours, opt_theirs = OurAdam(ours.parameters(), lr=0.01), torch.optim.Adam(theirs.parameters(), lr=0.01)
for _ in range(50):
    for model, opt in ((ours, opt_ours), (theirs, opt_theirs)):
        for p in model.parameters():
            p.grad = None
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
gap = max((a - b).abs().max().item() for a, b in zip(ours.parameters(), theirs.parameters(), strict=True))
print(f"after 50 steps, largest difference from torch.optim.Adam: {gap:.1e}")
