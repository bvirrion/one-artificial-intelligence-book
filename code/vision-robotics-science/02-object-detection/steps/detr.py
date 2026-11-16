"""Ch. 2's set-prediction detector: CNN features, a small transformer, 8 object queries, and a
loss on the best one-to-one matching of queries to objects. Trained once, in a cached run.
Chapter-local, not lab.

    trained(steps=20000, seed=0) -> model in eval mode with .history [[step, loss, mAP], ...]
    detect(model, images) -> per image (boxes, scores, labels), no NMS
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from detector import CLASSES, data
from lab import detection, detscenes
from lab.detection import hungarian, mean_ap
from lab.detscenes import images
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

QUERIES, D = 8, 64


class SetDetector(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        w = width
        self.backbone = nn.Sequential(
            nn.Conv2d(3, w, 3, 2, 1), nn.ReLU(), nn.Conv2d(w, 2 * w, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(2 * w, 2 * w, 3, 2, 1), nn.ReLU(), nn.Conv2d(2 * w, D, 1))
        self.position = nn.Parameter(0.02 * torch.randn(64, D))    # one per cell of the grid
        self.encoder = nn.TransformerEncoderLayer(D, 4, 128, dropout=0.0, batch_first=True)
        layer = nn.TransformerDecoderLayer(D, 4, 128, dropout=0.0, batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2)
        self.queries = nn.Parameter(0.02 * torch.randn(QUERIES, D))   # the object queries
        self.classify = nn.Linear(D, CLASSES + 1)               # the last class: no object
        self.box = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 4))

    def forward(self, x):
        cells = self.backbone(x).flatten(2).transpose(1, 2) + self.position   # (batch, 64, D)
        memory = self.encoder(cells)
        h = self.decoder(self.queries.expand(len(x), -1, -1), memory)        # (batch, 8, D)
        return self.classify(h), torch.sigmoid(self.box(h))   # boxes as (cx, cy, w, h) / 64


def as_cxcywh(boxes):
    b = torch.as_tensor(boxes, dtype=torch.float32) / 64
    return torch.cat([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1)


def set_loss(logits, boxes, scenes, l1_weight=5.0, empty_weight=0.1):
    """Match each image's queries to its objects (Hungarian, on -p(class) + 5 L1), then
    cross-entropy for every query (unmatched ones learn "no object"), L1 for the matched."""
    target = torch.full(logits.shape[:2], CLASSES)                # every query: no object
    l1, n = 0.0, 0
    for i, s in enumerate(scenes):
        gt = as_cxcywh(s.boxes)
        prob = logits[i].softmax(-1)[:, torch.as_tensor(s.labels)]   # (queries, objects)
        cost = -prob + l1_weight * torch.cdist(boxes[i], gt, p=1)
        q, o = hungarian(cost.detach().numpy())
        target[i, q] = torch.as_tensor(s.labels[o])
        l1 = l1 + F.l1_loss(boxes[i, q], gt[o], reduction="sum")
        n += len(o)
    weight = torch.ones(CLASSES + 1)
    weight[CLASSES] = empty_weight
    ce = F.cross_entropy(logits.flatten(0, 1), target.flatten(), weight=weight)
    return ce + l1_weight * l1 / max(n, 1)


def detect(model, ims):
    with torch.no_grad():
        logits, boxes = model(torch.as_tensor(ims))
    p = logits.softmax(-1)[..., :CLASSES]
    out = []
    for pi, b in zip(p.numpy(), boxes.numpy() * 64, strict=True):
        xyxy = np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
        out.append((xyxy, pi.max(1), pi.argmax(1)))
    return out


def evaluate(model, val):
    return mean_ap(detect(model, images(val)), [(s.boxes, s.labels) for s in val], CLASSES)[0]


def _stem(settings):
    key = fingerprint(Path(__file__), Path(detscenes.__file__), Path(detection.__file__),
                      sorted(settings.items()), torch.__version__)
    return f"vrs-detr-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    train, val = data()
    x = torch.tensor(images(train))
    torch.manual_seed(settings["seed"])
    model = SetDetector()
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=1e-4)
    batches = torch.Generator().manual_seed(settings["seed"])
    history = []
    for step in range(1, settings["steps"] + 1):
        i = torch.randint(0, len(train), (32,), generator=batches)
        loss = set_loss(*model(x[i]), [train[k] for k in i.tolist()])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % settings["every"] == 0:
            model.eval()
            history.append([step, loss.item(), evaluate(model, val)])
            model.train()
            print(history[-1], round(time.perf_counter() - begin), flush=True)
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(steps=20000, seed=0, lr=5e-4, every=1000):
    settings = {"steps": steps, "seed": seed, "lr": lr, "every": every}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = SetDetector()
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
