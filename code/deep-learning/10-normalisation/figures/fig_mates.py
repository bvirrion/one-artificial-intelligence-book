"""One test image's probability of its class, in training mode with random batch-mates, by batch size."""
import csv
from pathlib import Path

import torch
from lab.images import load_digits
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/10-normalisation"
train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(),
                      nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(300):
    batch = torch.randint(0, len(x), (32,))
    loss = F.cross_entropy(model(x[batch]), train_y[batch])
    opt.zero_grad()
    loss.backward()
    opt.step()
i = 211
g = torch.Generator().manual_seed(1)
model.eval()
with torch.no_grad():
    evaluated = F.softmax(model(tx[i : i + 1]), dim=1)[0, test_y[i]].item()
rows = []
with torch.no_grad():
    for n in (2, 4, 8, 16, 32, 64, 128):
        for _ in range(30):
            model.train()
            mates = tx[torch.randint(0, len(tx), (n - 1,), generator=g)]
            p = F.softmax(model(torch.cat([tx[i : i + 1], mates])), dim=1)[0, test_y[i]].item()
            rows.append([n, f"{p:.4f}", f"{evaluated:.4f}"])
with open(OUT / "mates.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["n", "train", "eval"])
    w.writerows(rows)
