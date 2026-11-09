"""Squared error on a softmax with C classes: the ratio is 2p(1-p)/(C-1), when the wrong classes share evenly."""
import torch
from torch.nn import functional as F

print("    C     p correct   d(CE)/dz    d(SE)/dz       ratio   2p(1-p)/(C-1)")
for classes in (2, 3, 10, 100):
    for z_value in (-2.0, -6.0):
        z = torch.tensor(z_value, dtype=torch.float64, requires_grad=True)
        logits = torch.cat([z.unsqueeze(0), torch.zeros(classes - 1, dtype=torch.float64)]).unsqueeze(0)
        p = F.softmax(logits, dim=1)[0, 0].item()
        ce = torch.autograd.grad(F.cross_entropy(logits, torch.tensor([0])), z, retain_graph=True)[0].item()
        target = F.one_hot(torch.tensor([0]), classes).double()
        se = torch.autograd.grad(F.mse_loss(F.softmax(logits, dim=1), target), z)[0].item()
        formula = 2 * p * (1 - p) / (classes - 1)
        print(f"{classes:5d}   {p:10.6f}   {ce:9.5f}   {se:10.7f}   {se / ce:9.6f}   {formula:13.6f}")
