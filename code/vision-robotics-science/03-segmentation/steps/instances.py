"""Ch. 3's instance masks: a head that reads the image inside a box and draws the mask of the
object the box is around, at 28 x 28, pasted back into the scene. Trained on true boxes,
jittered, in a cached run. Chapter-local, not lab.

    crop(ims, boxes, n=28) -> (rois, 3, n, n) bilinear samples inside each box, 10 % margin
    paste(logits, box, size=64) -> (size, size) mask logits, the head's output resampled
    trained(steps=3000, seed=0) -> head, eval mode, .history [[step, loss, mask IoU], ...]
    detector() -> ch. 2's one-stage detector, 10,000 steps of cross-entropy, anchors, detect
    found(scenes, keep=0.05) -> per scene (scores, labels, masks (k, 64, 64)): s09's pipeline
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import detscenes
from lab.detscenes import images
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from segnets import block, data
from torch import nn

N, MARGIN = 28, 0.1
CH02 = Path(__file__).resolve().parents[2] / "02-object-detection" / "steps"


def detector():
    sys.path.insert(0, str(CH02))
    import detector as d
    return d.trained(steps=10000, every=500), d.anchors(), d.detect


def grown(boxes):
    b = torch.as_tensor(np.asarray(boxes), dtype=torch.float32).reshape(-1, 4)
    pad = MARGIN * (b[:, 2:] - b[:, :2])
    return torch.cat([b[:, :2] - pad, b[:, 2:] + pad], 1)


def grid(boxes, n=N, size=64):
    """Sampling points on an n x n grid in each grown box, in grid_sample's [-1, 1] units."""
    b, t = grown(boxes), (torch.arange(n) + 0.5) / n
    x = b[:, 0, None] + t * (b[:, 2] - b[:, 0])[:, None]
    y = b[:, 1, None] + t * (b[:, 3] - b[:, 1])[:, None]
    points = torch.stack(torch.broadcast_tensors(x[:, None, :], y[:, :, None]), -1)
    return points / size * 2 - 1


def crop(ims, boxes, n=N):
    """ims (rois, 3, 64, 64), one image per box."""
    return F.grid_sample(torch.as_tensor(ims), grid(boxes, n), align_corners=False)


def paste(logits, box, size=64):
    """The inverse of crop: each scene pixel in the grown box reads the head's mask there."""
    b = grown(box)[0]
    c = torch.arange(size) + 0.5
    gx, gy = (c - b[0]) / (b[2] - b[0]) * 2 - 1, (c - b[1]) / (b[3] - b[1]) * 2 - 1
    g = torch.stack(torch.broadcast_tensors(gx[None, :], gy[:, None]), -1)[None]
    out = F.grid_sample(torch.as_tensor(logits).reshape(1, 1, N, N), g, align_corners=False,
                        padding_mode="zeros")[0, 0]
    inside = (g[0].abs() <= 1).all(-1)
    return torch.where(inside, out, torch.full_like(out, -20.0))


class MaskHead(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        w = width
        self.net = nn.Sequential(block(3, w), block(w, w), block(w, w), block(w, w),
                                 nn.Conv2d(w, 1, 1))

    def forward(self, rois):
        return self.net(rois)[:, 0]                                   # (rois, N, N) logits


def rois(scenes, rng, jitter=0.1):
    """Every object of the scenes, its true box moved and resized by up to jitter x side."""
    ims, boxes, targets = [], [], []
    for s in scenes:
        for b, m in zip(s.boxes, s.masks, strict=True):
            side = np.r_[b[2:] - b[:2], b[2:] - b[:2]]
            ims.append(s.image)
            boxes.append(b + rng.uniform(-jitter, jitter, 4) * side)
            targets.append(m)
    boxes = np.array(boxes, np.float32)
    t = torch.tensor(np.array(targets, np.float32))[:, None]
    target = F.grid_sample(t, grid(boxes), mode="nearest", align_corners=False)[:, 0]
    return crop(np.stack(ims), boxes), target


def _stem(settings):
    key = fingerprint(Path(__file__), Path(detscenes.__file__), sorted(settings.items()),
                      torch.__version__)
    return f"vrs-maskhead-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    train, val = data()
    vx, vt = rois(val, np.random.default_rng(99), jitter=0.0)
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    head = MaskHead()
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    history = []
    for step in range(1, settings["steps"] + 1):
        x, t = rois([train[i] for i in rng.integers(0, len(train), 24)], rng)
        loss = F.binary_cross_entropy_with_logits(head(x), t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % settings["every"] == 0:
            with torch.no_grad():
                p = head(vx) > 0
            inter, union = (p & (vt > 0.5)).sum((1, 2)), (p | (vt > 0.5)).sum((1, 2))
            history.append([step, loss.item(), (inter / union.clamp(min=1)).mean().item()])
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(head.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(steps=3000, seed=0, every=500):
    settings = {"steps": steps, "seed": seed, "every": every}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    head = MaskHead()
    head.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    head.history, head.seconds = report["history"], report["seconds"]
    return head.eval()


def found(scenes, keep=0.05):
    model, anchors, detect = detector()
    head, out = trained(), []
    for s, (boxes, scores, labels) in zip(scenes, detect(model, images(scenes), anchors),
                                          strict=True):
        k = scores > keep
        with torch.no_grad():
            logits = head(crop(np.repeat(s.image[None], k.sum(), 0), boxes[k]))
        masks = [paste(m, b[None]).numpy() > 0 for m, b in zip(logits, boxes[k], strict=True)]
        out.append((scores[k], labels[k], np.array(masks, bool).reshape(-1, 64, 64)))
    return out


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
