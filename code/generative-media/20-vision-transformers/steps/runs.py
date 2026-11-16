"""Chapter 20's runs, each trained once and cached: a small ViT or Book 3's small CNN, of about
the same number of parameters, reading five kinds of label off lab.scenes images (colour,
shape, size and cell of a lone object; the relation of two), trained for the same number of
steps on 800 to 20,000 scenes."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import nets, scene_qa, scenes, vit
from lab.stepruns import trained
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the cached run starts elsewhere

KINDS = tuple(scene_qa.LABELS)
SIZES = [len(v) for v in scene_qa.LABELS.values()]
TRAIN_SEED, TEST_SEED = 20_000, 20_999
FLIP = {"where": [2, 1, 0, 5, 4, 3, 8, 7, 6], "relation": [1, 0, 2, 3]}  # left and right swap


def data(n, seed):
    """n scenes of one or two objects: images (n, 3, 32, 32), labels (n, 5), -1 if none."""
    s = scenes.make_scenes(n, seed)
    return s.images, torch.tensor(scene_qa.label_table(s.objects))


class Classifier(nn.Module):
    """A body to one vector per image, then one linear map to the logits of all five kinds."""

    def __init__(self, kind, positions=True, patch=4):
        super().__init__()
        if kind == "vit":
            self.vit = vit.ViT(vit.ViTConfig(patch=patch, d=32, heads=2, layers=2,
                                             positions=positions))
            self.head = nn.Linear(32, sum(SIZES))
        else:
            self.vit, self.head = None, nets.small_cnn(3, sum(SIZES), width=8, size=32)

    def forward(self, images):
        """(B, 3, 32, 32) -> list of five (B, classes) logits."""
        out = self.head(self.vit.features(images)[:, 0] if self.vit else images)
        return list(out.split(SIZES, 1))


def augment(x, y, g):
    """A random half mirrored left to right, labels mirrored with them; shifts of one pixel."""
    x, y = x.clone(), y.clone()
    flip = torch.rand(len(x), generator=g) < 0.5
    x[flip] = x[flip].flip(-1)
    for k, perm in FLIP.items():
        col, table = KINDS.index(k), torch.tensor(perm)
        has = flip & (y[:, col] >= 0)
        y[has, col] = table[y[has, col]]
    shift = torch.randint(-1, 2, (2,), generator=g).tolist()
    return x.roll(shift, (-2, -1)), y


def loss_of(logits, y):
    return sum(F.cross_entropy(z, y[:, i], ignore_index=-1) for i, z in enumerate(logits))


def train(name, kind, n, aug=False, positions=True, patch=4, steps=1500, batch=64):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    images, labels = data(n, TRAIN_SEED)
    model = Classifier(kind, positions, patch)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    log, start = [], time.time()
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            warm, decay = min(1.0, step / 100), 0.5 * (1 + np.cos(np.pi * step / steps))
            group["lr"] = 2e-3 * warm * decay
        idx = torch.randint(n, (batch,), generator=g)
        x, y = images[idx], labels[idx]
        if aug:
            x, y = augment(x, y, g)
        loss = loss_of(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            log.append((step, float(loss.detach())))
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start,
            "params": sum(p.numel() for p in model.parameters())}


# The training runs
def load(kind, n, aug=False, positions=True, patch=4):
    name = f"{kind}-{n}" + ("-aug" if aug else "") + ("" if positions else "-nopos") + (
        "" if patch == 4 else f"-p{patch}")
    run = trained(__file__, name, kind, n, aug, positions, patch)
    model = Classifier(kind, positions, patch)
    model.load_state_dict(run["state"])
    return model.eval(), run


TEST = data(2000, TEST_SEED)


@torch.no_grad()
def accuracy(model, images=TEST[0], labels=TEST[1]):
    """Accuracy in % per kind over the test scenes that have that label, and their mean."""
    logits = model(images)
    acc = [100 * float((z.argmax(1) == labels[:, i])[labels[:, i] >= 0].float().mean())
           for i, z in enumerate(logits)]
    return dict(zip(KINDS, acc, strict=True)) | {"mean": float(np.mean(acc))}
