"""Ch. 2's one-stage detector: anchors, their targets, the network, its loss, decoding, and a
training run cached on first use. Chapter-local, not lab.

    anchors(sizes) -> (8 * 8 * len(sizes), 4) boxes, row by row, then column, then size
    assign(anchors, boxes, best=True) -> per anchor: object + 1, 0 background, -1 ignored
    trained(sizes=SIZES, best=True, focal=False, seed=0, steps=2000) -> model, eval mode,
        .history [[step, objectness, class, box, mAP], ...], .seconds and .settings
    detect(model, images, threshold=0.05, nms_at=0.5) -> per image (boxes, scores, labels)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import detection, detscenes
from lab.detection import iou, mean_ap, nms
from lab.detscenes import images, make_scenes
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

SIZES = (10.0, 16.0, 24.0)   # anchor sides in pixels, one square anchor of each per cell
STRIDE, GRID, CLASSES = 8, 8, 4


def anchors(sizes=SIZES):
    c = np.arange(STRIDE / 2, STRIDE * GRID, STRIDE)        # cell centres 4, 12, ..., 60
    cy, cx = np.meshgrid(c, c, indexing="ij")
    return np.stack([np.stack([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], -1)
                     for s in sizes], 2).reshape(-1, 4)


def assign(anchors, boxes, pos=0.5, neg=0.4, best=True):
    target = np.zeros(len(anchors), np.int64)               # background
    if len(boxes) == 0:
        return target
    m = iou(anchors, boxes)                                 # (anchors, objects)
    top, which = m.max(1), m.argmax(1)
    target[top >= neg] = -1                                 # neither: ignored
    target[top >= pos] = which[top >= pos] + 1
    if best:                                            # each object claims its best anchor
        target[m.argmax(0)] = np.arange(len(boxes)) + 1
    return target


def encode(boxes, anchors):
    """Each box from its anchor: centre shift in anchor widths, log of the size ratio."""
    wa, ha = anchors[:, 2] - anchors[:, 0], anchors[:, 3] - anchors[:, 1]
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    dx = (boxes[:, 0] + boxes[:, 2] - anchors[:, 0] - anchors[:, 2]) / 2 / wa
    dy = (boxes[:, 1] + boxes[:, 3] - anchors[:, 1] - anchors[:, 3]) / 2 / ha
    return np.stack([dx, dy, np.log(w / wa), np.log(h / ha)], 1)


def decode(offsets, anchors):
    wa, ha = anchors[:, 2] - anchors[:, 0], anchors[:, 3] - anchors[:, 1]
    cx = (anchors[:, 0] + anchors[:, 2]) / 2 + offsets[:, 0] * wa
    cy = (anchors[:, 1] + anchors[:, 3]) / 2 + offsets[:, 1] * ha
    w, h = wa * np.exp(offsets[:, 2]), ha * np.exp(offsets[:, 3])   # never negative
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


class OneStage(nn.Module):
    """Four convolutions to an 8 x 8 grid of features, then, for each anchor of each cell, one
    objectness logit, CLASSES class logits and four box offsets."""

    def __init__(self, n_anchors=3, width=16):
        super().__init__()
        w = width
        self.backbone = nn.Sequential(
            nn.Conv2d(3, w, 3, 2, 1), nn.ReLU(), nn.Conv2d(w, 2 * w, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(2 * w, 2 * w, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(2 * w, 2 * w, 3, 1, 1), nn.ReLU())
        self.head = nn.Conv2d(2 * w, n_anchors * (1 + CLASSES + 4), 1)
        self.n_anchors = n_anchors

    def forward(self, x):
        out = self.head(self.backbone(x))                   # (batch, A * 9, 8, 8)
        out = out.view(len(x), self.n_anchors, 1 + CLASSES + 4, GRID, GRID)
        out = out.permute(0, 3, 4, 1, 2).reshape(len(x), -1, 1 + CLASSES + 4)
        return out[..., 0], out[..., 1:1 + CLASSES], out[..., 1 + CLASSES:]


def targets(scenes, anchors, best=True):
    """Per anchor: 0 background, -1 ignored, 1 + class for a positive; and its box offsets."""
    classes, offsets = [], []
    for s in scenes:
        t = assign(anchors, s.boxes, best=best)
        pos = t > 0
        d = np.zeros((len(anchors), 4), np.float32)
        d[pos] = encode(s.boxes[t[pos] - 1], anchors[pos])
        classes.append(np.where(pos, s.labels[np.maximum(t, 1) - 1] + 1, t))
        offsets.append(d)
    return torch.tensor(np.array(classes)), torch.tensor(np.array(offsets))


def objectness_loss(logit, positive, focal=False, gamma=2.0, alpha=0.25):
    ce = F.binary_cross_entropy_with_logits(logit, positive.float(), reduction="none")
    if not focal:
        return ce
    p = torch.sigmoid(logit)
    p_true = torch.where(positive, p, 1 - p)            # the probability of the right answer
    weight = torch.where(positive, alpha, 1 - alpha)
    return weight * (1 - p_true) ** gamma * ce


def loss(model, x, classes, offsets, focal=False):
    obj, logits, d = model(x)
    pos, used = classes > 0, classes >= 0
    n = pos.sum().clamp(min=1)                              # normalise by the positives
    l_obj = objectness_loss(obj, pos, focal)[used].sum() / n
    l_cls = F.cross_entropy(logits[pos], classes[pos] - 1, reduction="sum") / n
    l_box = F.smooth_l1_loss(d[pos], offsets[pos], beta=1 / 9, reduction="sum") / n
    return l_obj, l_cls, l_box


def detect(model, ims, anchors, threshold=0.05, nms_at=0.5):
    with torch.no_grad():
        obj, logits, d = model(torch.as_tensor(ims))
    score = (torch.sigmoid(obj)[..., None] * torch.softmax(logits, -1)).numpy()
    out = []
    for s, dd in zip(score, d.numpy(), strict=True):
        best, label = s.max(1), s.argmax(1)
        k = best > threshold
        boxes, best, label = decode(dd[k], anchors[k]), best[k], label[k]
        keep = np.arange(len(best)) if nms_at is None else nms(boxes, best, nms_at)
        out.append((boxes[keep], best[keep], label[keep]))
    return out


def data(n_train=2000, n_val=300):
    return make_scenes(n_train, seed=1), make_scenes(n_val, seed=2)


def evaluate(model, val, anchors, **kw):
    found = detect(model, images(val), anchors, **kw)
    return mean_ap(found, [(s.boxes, s.labels) for s in val], CLASSES)[0]


def _stem(settings):
    key = fingerprint(Path(__file__), Path(detscenes.__file__), Path(detection.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-onestage-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    train, val = data()
    a = anchors(settings["sizes"])
    classes, offsets = targets(train, a, settings["best"])
    x = torch.tensor(images(train))
    torch.manual_seed(settings["seed"])
    model = OneStage(len(settings["sizes"]))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    batches = torch.Generator().manual_seed(settings["seed"])
    history = []
    for step in range(1, settings["steps"] + 1):
        i = torch.randint(0, len(train), (32,), generator=batches)
        parts = loss(model, x[i], classes[i], offsets[i], settings["focal"])
        opt.zero_grad()
        sum(parts).backward()
        opt.step()
        if step % settings["every"] == 0:
            model.eval()
            history.append([step, *(p.item() for p in parts), evaluate(model, val, a)])
            model.train()
    positives = (classes > 0).sum().item() / len(train)
    report = {"settings": settings, "history": history, "positives": positives,
              "seconds": time.perf_counter() - begin}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(sizes=SIZES, best=True, focal=False, seed=0, steps=2000, every=250):
    settings = {"sizes": list(sizes), "best": best, "focal": focal, "seed": seed,
                "steps": steps, "every": every}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = OneStage(len(sizes))
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    model.settings = report
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
