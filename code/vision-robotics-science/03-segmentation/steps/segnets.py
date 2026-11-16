"""Ch. 3's segmentation networks, their losses and measures, and training runs cached on first
use. Chapter-local, not lab.

    class_map(scene) -> (H, W) labels: 0 background, 1 + class
    FCN(), UNet(), trained(net="fcn", loss="ce", steps=2000, seed=0) -> model, eval mode,
        with .history [[step, loss, mean IoU], ...]
    predict(model, images) -> (n, H, W) labels
    mean_iou(pred, truth) -> (mean over classes present, per-class IoU)
    boundary_error(pred, truth) -> mean distance in pixels from each edge pixel to the other's
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from lab import detscenes
from lab.detscenes import images, make_scenes
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from scipy import ndimage
from torch import nn

CLASSES = 5   # background and four shapes


def class_map(scene):
    out = np.zeros(scene.image.shape[1:], np.int64)
    for mask, label in zip(scene.masks, scene.labels, strict=True):
        out[mask] = label + 1
    return out


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.ReLU())


class FCN(nn.Module):
    """Three stride-2 convolutions to 1/8 of the side, a class score per cell, then bilinear
    upsampling back to every pixel."""

    def __init__(self, width=16, up="bilinear"):
        super().__init__()
        w = width
        self.encoder = nn.Sequential(block(3, w, 2), block(w, 2 * w, 2),
                                     block(2 * w, 2 * w, 2), block(2 * w, 2 * w))
        self.classify = nn.Conv2d(2 * w, CLASSES, 1)
        self.up = up
        if up == "transposed":                                    # learnt upsampling, x8
            self.upsample = nn.ConvTranspose2d(CLASSES, CLASSES, 16, stride=8, padding=4)

    def forward(self, x):
        scores = self.classify(self.encoder(x))                   # (batch, 5, 8, 8)
        if self.up == "transposed":
            return self.upsample(scores)
        return F.interpolate(scores, size=x.shape[-2:], mode="bilinear", align_corners=False)


class UNet(nn.Module):
    """Two levels down and two up; each way up joins the features of the same size on the way
    down (the skip connections) before its convolution."""

    def __init__(self, width=8):
        super().__init__()
        w = width
        self.down1, self.down2 = block(3, w), block(w, 2 * w, 2)              # 64, 32
        self.bottom = nn.Sequential(block(2 * w, 4 * w, 2), block(4 * w, 4 * w))  # 16
        self.up2, self.up1 = block(4 * w + 2 * w, 2 * w), block(2 * w + w, w)
        self.classify = nn.Conv2d(w, CLASSES, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        b = self.bottom(d2)
        u2 = self.up2(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear"), d2], 1))
        u1 = self.up1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear"), d1], 1))
        return self.classify(u1)


def dice_loss(logits, target, eps=1.0):
    """One minus the mean over classes of 2 |P n T| / (|P| + |T|), with soft P."""
    p = logits.softmax(1)
    t = F.one_hot(target, CLASSES).permute(0, 3, 1, 2).float()
    inter, total = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (total + eps)).mean()


def predict(model, ims):
    with torch.no_grad():
        return model(torch.as_tensor(ims)).argmax(1).numpy()


def mean_iou(pred, truth, classes=CLASSES):
    ious = []
    for c in range(classes):
        p, t = pred == c, truth == c
        union = (p | t).sum()
        ious.append((p & t).sum() / union if union else np.nan)
    return float(np.nanmean(ious)), ious


def edges(labels):
    """Pixels whose label differs from the pixel to the right or below."""
    e = np.zeros(labels.shape, bool)
    e[..., :, :-1] |= labels[..., :, :-1] != labels[..., :, 1:]
    e[..., :-1, :] |= labels[..., :-1, :] != labels[..., 1:, :]
    return e


def boundary_error(pred, truth):
    """Mean over images of the symmetric mean distance between the two sets of edge pixels."""
    out = []
    for p, t in zip(pred, truth, strict=True):
        ep, et = edges(p), edges(t)
        if not ep.any() or not et.any():
            continue
        to_t, to_p = ndimage.distance_transform_edt(~et), ndimage.distance_transform_edt(~ep)
        out.append((to_t[ep].mean() + to_p[et].mean()) / 2)
    return float(np.mean(out))


def data(n_train=2000, n_val=300):
    train, val = make_scenes(n_train, seed=1), make_scenes(n_val, seed=2)
    return train, val


def crops(scenes, per_scene=8, size=64, seed=0):
    """Random size x size windows of larger scenes, each with the masks and labels in it."""
    rng, out = np.random.default_rng(seed), []
    for k, s in enumerate(scenes):
        for _ in range(per_scene):
            y, x = rng.integers(0, s.image.shape[1] - size + 1, 2)
            m = s.masks[:, y:y + size, x:x + size]
            seen = m.any((1, 2))
            out.append(SimpleNamespace(image=s.image[:, y:y + size, x:x + size],
                                       masks=m[seen], labels=s.labels[seen], scene=k))
    return out


def leak_data(split):
    """Crops of 80 scenes of 96 x 96, split at random ("crops") or by scene ("scenes")."""
    big = make_scenes(80, seed=8, size=96, n_objects=(4, 10))
    pool = crops(big)
    if split == "crops":
        test = set(np.random.default_rng(0).permutation(len(pool))[:len(pool) // 5].tolist())
    else:
        test = {i for i, c in enumerate(pool) if c.scene >= 64}
    return ([c for i, c in enumerate(pool) if i not in test],
            [c for i, c in enumerate(pool) if i in test])


def fresh_crops():
    """Crops of 40 scenes no split has seen."""
    return crops(make_scenes(40, seed=9, size=96, n_objects=(4, 10)), seed=1)


NETS = {"fcn": FCN, "unet": UNet, "transposed": lambda: FCN(up="transposed")}


def _stem(settings):
    key = fingerprint(Path(__file__), Path(detscenes.__file__), sorted(settings.items()),
                      torch.__version__)
    return f"vrs-seg-{settings['net']}-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    train, val = data() if settings["split"] is None else leak_data(settings["split"])
    x, y = torch.tensor(images(train)), torch.tensor(np.stack([class_map(s) for s in train]))
    truth = np.stack([class_map(s) for s in val])
    torch.manual_seed(settings["seed"])
    model = NETS[settings["net"]]()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    batches = torch.Generator().manual_seed(settings["seed"])
    history = []
    for step in range(1, settings["steps"] + 1):
        i = torch.randint(0, len(train), (32,), generator=batches)
        out = model(x[i])
        loss = F.cross_entropy(out, y[i])
        if settings["loss"] == "dice":
            loss = loss + dice_loss(out, y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % settings["every"] == 0:
            model.eval()
            miou = mean_iou(predict(model, images(val)), truth)[0]
            history.append([step, loss.item(), miou])
            model.train()
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(net="fcn", loss="ce", steps=2000, seed=0, every=500, split=None):
    settings = {"net": net, "loss": loss, "steps": steps, "seed": seed, "every": every,
                "split": split}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = NETS[net]()
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
