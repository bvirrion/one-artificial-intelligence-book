"""A small contrastive image-text model (Book 13 ch. 21; ch. 22 reuses its image encoder).

Two encoders into one space: lab.vit's ViT for the image (its class token), and a small
transformer over the words of lab.scenes captions (lab.scenes.VOCAB, mean of its tokens). Each
side ends in a linear projection to DIM numbers, normalised. The loss is the symmetric InfoNCE
of a batch: cross-entropy of each image against all captions, and of each caption against all
images, with the similarities multiplied by a logit scale, learned (log-parametrised) or fixed.

TextEncoder(d=32, layers=2, heads=2, length=12); ClipModel(cfg); clip_loss(img, txt, scale)
CONFIGS: name -> {"scale": None (learned, from 1 / 0.07) or a fixed value, "batch", "steps",
"n", "exclude"}; train_clip(cfg) -> {"state", "log", "seconds"}; clip_model(name) -> (model
in eval mode, run), trained once in a child process and cached.
"""
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from lab import scenes, vit
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from lab.vit import EncoderBlock

DIM, LENGTH = 32, 12
HELD_OUT = (("red", "triangle"), ("blue", "cross"), ("green", "disc"), ("yellow", "square"),
            ("purple", "triangle"), ("cyan", "cross"))  # never in a training caption
BASE = {"scale": None, "batch": 128, "steps": 1500, "n": 20_000, "exclude": HELD_OUT}
CONFIGS = {"learned": BASE, "fixed_1": BASE | {"scale": 1.0},
           "fixed_14": BASE | {"scale": 1 / 0.07}, "batch_16": BASE | {"batch": 16},
           "batch_512": BASE | {"batch": 512, "steps": 375}}


class TextEncoder(nn.Module):
    """Words of a caption -> one vector: embeddings, learned positions, encoder blocks, and
    the mean over the caption's words."""

    def __init__(self, d=32, layers=2, heads=2, length=LENGTH):
        super().__init__()
        self.token = nn.Embedding(len(scenes.VOCAB), d)
        self.position = nn.Parameter(0.02 * torch.randn(1, length, d))
        self.blocks = nn.ModuleList(EncoderBlock(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, ids, mask):
        x = self.token(ids) + self.position[:, : ids.shape[1]]
        keep = mask[:, None, None, :]  # padding is never attended to
        for block in self.blocks:
            h = block.norm1(x)
            out, block.weights = block.attention(h, h, h, keep)
            x = x + out
            x = x + block.mlp(block.norm2(x))
        x = self.norm(x) * mask[..., None]
        return x.sum(1) / mask.sum(1, keepdim=True)


class ClipModel(nn.Module):
    def __init__(self, scale=None):
        super().__init__()
        self.image = vit.ViT(vit.ViTConfig(d=32, heads=2, layers=2))
        self.text = TextEncoder()
        self.image_proj, self.text_proj = nn.Linear(32, DIM), nn.Linear(32, DIM)
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale or 1 / 0.07)),
                                      requires_grad=scale is None)

    def embed_images(self, images):
        return F.normalize(self.image_proj(self.image.features(images)[:, 0]), dim=-1)

    def embed_texts(self, captions):
        ids, mask = scenes.encode_captions(captions, LENGTH)
        return F.normalize(self.text_proj(self.text(ids, mask)), dim=-1)

    def scale(self):
        return self.log_scale.exp().clamp(max=100.0)


def clip_loss(img, txt, scale):
    """Symmetric InfoNCE: (B, D) unit image and text vectors, row i of each a matching pair."""
    logits = scale * img @ txt.T
    target = torch.arange(len(img))
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def train_clip(cfg, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    data = scenes.make_scenes(cfg["n"], 21_000, exclude=cfg["exclude"])
    model = ClipModel(cfg["scale"])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    log, start = [], time.time()
    for step in range(1, cfg["steps"] + 1):
        for group in opt.param_groups:
            group["lr"] = 2e-3 * min(1.0, step / 100) * 0.5 * (1 + math.cos(math.pi * step /
                                                                           cfg["steps"]))
        idx = torch.randperm(cfg["n"], generator=g)[: cfg["batch"]]
        img = model.embed_images(data.images[idx])
        txt = model.embed_texts([data.captions[i] for i in idx.tolist()])
        loss = clip_loss(img, txt, model.scale())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, cfg["steps"] // 15) == 0:
            log.append((step, float(loss.detach()), float(model.scale().detach())))
    return {"state": model.state_dict(), "log": log, "seconds": time.time() - start}


def _stem(name):
    here = Path(__file__).resolve()
    lab = here.parent
    parts = [here, lab / "vit.py", lab / "scenes.py", lab / "images.py", lab / "attention.py",
             lab / "denoisers.py", CONFIGS[name]]
    return f"clip-{name}-" + fingerprint(*parts)


def clip_model(name="learned"):
    """(ClipModel in eval mode, {log, seconds}) for a name of CONFIGS, trained once."""
    stem = _stem(name)
    cache = cached_run(stem, [sys.executable, "-m", "lab.clip_small", name], (".pt",))
    run = torch.load(cache / f"{stem}.pt", weights_only=True)
    model = ClipModel(CONFIGS[name]["scale"])
    model.load_state_dict(run["state"])
    return model.eval(), {"log": run["log"], "seconds": run["seconds"]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    name = sys.argv[1]
    result = train_clip(CONFIGS[name])
    atomic_save(result, cache_dir() / f"{_stem(name)}.pt")
    print(json.dumps({"name": name, "seconds": result["seconds"], "last": result["log"][-1]}))
