"""One label per pixel from its own colour alone: a small network on the three numbers of each
pixel, scored by pixel accuracy and by IoU per class, beside an answer of "background"
everywhere."""
import numpy as np
import torch
import torch.nn.functional as F
from lab.detscenes import images
from segnets import class_map, data, mean_iou

train, val = data()
x = torch.tensor(images(train)).permute(0, 2, 3, 1).reshape(-1, 3)    # one row per pixel
y = torch.tensor(np.stack([class_map(s) for s in train])).reshape(-1)
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(3, 32), torch.nn.ReLU(), torch.nn.Linear(32, 5))
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
g = torch.Generator().manual_seed(0)
for _ in range(2000):
    i = torch.randint(0, len(x), (4096,), generator=g)
    loss = F.cross_entropy(model(x[i]), y[i])
    opt.zero_grad()
    loss.backward()
    opt.step()

truth = np.stack([class_map(s) for s in val])
with torch.no_grad():
    colour = model(torch.tensor(images(val)).permute(0, 2, 3, 1)).argmax(-1).numpy()
for name, pred in [("all background", np.zeros_like(truth)), ("colour of the pixel", colour)]:
    miou, per_class = mean_iou(pred, truth)
    print(f"{name:>20}: pixel accuracy {(pred == truth).mean():.3f}, mean IoU {miou:.3f},"
          f" per class {np.round(per_class, 3).tolist()}")
