"""Two stages: the trained detector's objectness proposes ten boxes per image; a second head
reads features sampled inside each box and decides its class and a finer box."""
import time

import numpy as np
import torch
import torch.nn.functional as F
from detector import CLASSES, anchors, data, decode, detect, encode, trained
from lab.detection import iou, mean_ap, nms
from lab.detscenes import images
from torch import nn

model, (train, val), a = trained(), data(), anchors()


def proposals(ims, k=10):
    with torch.no_grad():
        obj, _, d = model(torch.as_tensor(ims))
    out = []
    for o, dd in zip(torch.sigmoid(obj).numpy(), d.numpy(), strict=True):
        boxes = decode(dd, a)
        keep = nms(boxes, o, 0.7)[:k]                     # loose NMS, then the k best
        out.append(boxes[keep])
    return out


def roi_features(ims, boxes, n=4):
    """Bilinear samples of the stride-4 feature map on an n x n grid inside each box."""
    with torch.no_grad():
        fmap = model.backbone[:4](torch.as_tensor(ims))     # (batch, 32, 16, 16)
    t = (torch.arange(n) + 0.5) / n
    feats = []
    for f, b in zip(fmap, boxes, strict=True):
        b = torch.as_tensor(b, dtype=torch.float32)
        x = b[:, 0, None] + t * (b[:, 2] - b[:, 0])[:, None]  # (rois, n) sample columns
        y = b[:, 1, None] + t * (b[:, 3] - b[:, 1])[:, None]
        grid = torch.stack(torch.broadcast_tensors(x[:, None, :], y[:, :, None]), -1) / 32 - 1
        feats.append(F.grid_sample(f.expand(len(b), -1, -1, -1), grid, align_corners=False))
    return torch.cat(feats).flatten(1)                       # (all rois, 32 * n * n)


def labelled(scenes, boxes):
    """Each proposal's class (0 background, else 1 + the class of the truth it overlaps at
    0.5) and its offsets to that truth."""
    classes, offsets = [], []
    for s, b in zip(scenes, boxes, strict=True):
        m = iou(b, s.boxes)
        j, good = m.argmax(1), m.max(1) >= 0.5
        classes.append(np.where(good, s.labels[j] + 1, 0))
        offsets.append(np.where(good[:, None], encode(s.boxes[j], b), 0))
    classes, offsets = np.concatenate(classes), np.concatenate(offsets)
    return torch.tensor(classes), torch.tensor(offsets).float()


boxes = proposals(images(train))
x = roi_features(images(train), boxes)
y, d = labelled(train, boxes)
torch.manual_seed(0)
head = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Linear(128, 1 + CLASSES + 4))
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(0)
for _ in range(3000):
    i = torch.randint(0, len(x), (256,), generator=g)
    out, pos = head(x[i]), y[i] > 0
    loss = F.cross_entropy(out[:, :1 + CLASSES], y[i]) + F.smooth_l1_loss(
        out[pos, 1 + CLASSES:], d[i][pos], beta=1 / 9)
    opt.zero_grad()
    loss.backward()
    opt.step()

start = time.perf_counter()
found, vb = [], proposals(images(val))
with torch.no_grad():
    out = head(roi_features(images(val), vb)).split([len(b) for b in vb])
for o, b in zip(out, vb, strict=True):
    p = torch.softmax(o[:, :1 + CLASSES], 1)[:, 1:].numpy()
    fine = decode(o[:, 1 + CLASSES:].numpy(), b)
    keep = nms(fine, p.max(1), 0.5)
    found.append((fine[keep], p.max(1)[keep], p.argmax(1)[keep]))
two = time.perf_counter() - start
start = time.perf_counter()
detect(model, images(val), a)
one = time.perf_counter() - start
truth = [(s.boxes, s.labels) for s in val]
print(f"{y.gt(0).float().mean():.3f} of {len(y)} training proposals are objects")
hit = [(iou(s.boxes, b) >= 0.5).any(1) for s, b in zip(val, vb, strict=True)]
print(f"held-out objects with a proposal at IoU >= 0.5: {np.mean(np.concatenate(hit)):.3f}")
print(f"mAP one stage {model.history[-1][-1]:.3f};"
      f" two stages {mean_ap(found, truth, CLASSES)[0]:.3f}")
print(f"laptop, one thread: {1000 * one / len(val):.2f} ms per image for one stage,"
      f" {1000 * two / len(val):.2f} ms for two")
