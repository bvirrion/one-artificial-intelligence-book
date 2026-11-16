"""One box per image: a small CNN regresses the box of the only object in the scene."""
import numpy as np
import torch
import torch.nn.functional as F
from lab.detection import iou
from lab.detscenes import images, make_scenes
from torch import nn

torch.manual_seed(0)
train = make_scenes(2000, seed=1, n_objects=(1, 1))
val = make_scenes(300, seed=2, n_objects=(1, 1))
x, y = torch.tensor(images(train)), torch.tensor(np.stack([s.boxes[0] for s in train])) / 64

model = nn.Sequential(                                    # 64 -> 32 -> 16 -> 8 pixels a side
    nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
    nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 8 * 8, 4))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(0)
for step in range(1, 2001):
    i = torch.randint(0, len(train), (32,), generator=g)
    loss = F.smooth_l1_loss(model(x[i]), y[i], beta=0.02)  # x0, y0, x1, y1 over 64
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0:
        print(f"step {step:4d}  loss {loss.item():.5f}")

with torch.no_grad():
    pred = model(torch.tensor(images(val))).numpy() * 64
score = np.array([iou(p, s.boxes[0])[0, 0] for p, s in zip(pred, val, strict=True)])
print(f"mean IoU {score.mean():.3f}; above 0.5 for {(score > 0.5).mean():.0%} of the images")
print("first image: truth", np.round(val[0].boxes[0], 1), "predicted", np.round(pred[0], 1))
