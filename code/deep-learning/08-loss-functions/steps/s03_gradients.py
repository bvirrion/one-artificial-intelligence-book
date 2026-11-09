import torch
from torch.nn import functional as F

print("    z    p correct   d(CE)/dz    d(SE)/dz     ratio   2p(1-p)")
for value in (-8.0, -4.0, -2.0, 0.0, 2.0, 4.0):
    z = torch.tensor(value, requires_grad=True)
    logits = torch.stack([z, torch.tensor(0.0)]).unsqueeze(0)
    ce = F.cross_entropy(logits, torch.tensor([0]))
    g_ce = torch.autograd.grad(ce, z)[0].item()
    p = F.softmax(logits, dim=1)
    se = F.mse_loss(p, torch.tensor([[1.0, 0.0]]))
    g_se = torch.autograd.grad(se, z)[0].item()
    q = p[0, 0].item()
    print(f"{value:5.0f}  {q:10.5f}  {g_ce:9.5f}  {g_se:10.6f}  {g_se / g_ce:8.5f}  {2 * q * (1 - q):8.5f}")
