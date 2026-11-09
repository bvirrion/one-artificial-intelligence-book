"""Cross-entropy and squared error on a softmax, and their gradients, against the logit."""
import csv
from pathlib import Path

import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/08-loss-functions"
rows = []
for value in torch.linspace(-8, 8, 161, dtype=torch.float64).tolist():
    z = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    logits = torch.stack([z, torch.tensor(0.0, dtype=torch.float64)]).unsqueeze(0)
    ce = F.cross_entropy(logits, torch.tensor([0]))
    g_ce = torch.autograd.grad(ce, z)[0].item()
    se = F.mse_loss(F.softmax(logits, dim=1), torch.tensor([[1.0, 0.0]], dtype=torch.float64))
    g_se = torch.autograd.grad(se, z)[0].item()
    rows.append([value, ce.item(), se.item(), abs(g_ce), abs(g_se)])
with (OUT / "two_losses.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["z", "ce", "se", "gce", "gse"])
    w.writerows([[f"{v:.6g}" for v in row] for row in rows])
