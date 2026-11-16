"""One box per image on scenes of two objects: the box of the first one drawn."""
import numpy as np
import torch
import torch.nn.functional as F
from lab.detection import iou
from lab.detscenes import images, make_scenes
from torch import nn

torch.manual_seed(0)
train = make_scenes(2000, seed=1, n_objects=(2, 2))
val = [s for s in make_scenes(300, seed=2, n_objects=(2, 2)) if len(s.boxes) == 2]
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
score = np.array([iou(p, s.boxes)[0] for p, s in zip(pred, val, strict=True)])
best = score.max(1)                                  # the nearer of the two objects
print(f"mean IoU with the first object {score[:, 0].mean():.3f}, with the nearer"
      f" {best.mean():.3f}; above 0.5 for {(best > 0.5).mean():.0%} of the images")
first = np.array([s.boxes[0] for s in val])
mean_box = np.array([s.boxes.mean(0) for s in val])
centre = (pred[:, :2] + pred[:, 2:]) / 2
for name, b in [("the first object", first), ("the mean box", mean_box)]:
    gap = np.linalg.norm(centre - (b[:, :2] + b[:, 2:]) / 2, axis=1).mean()
    print(f"predicted centre to the centre of {name}: {gap:.1f} pixels")
print("first image: truth", val[0].boxes.tolist(), "predicted", pred[0].round(1))
