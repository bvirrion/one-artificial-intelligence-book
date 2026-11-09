import importlib
import json
import sys
from pathlib import Path

import torch
from lab.runcache import ROOT, cache_dir, cached_run, fingerprint
from s01_views import augment
from s02_matrix import encoder
from s03_infonce import info_nce

STEPS = Path(__file__).resolve().parent
RUN = STEPS.parent / "contrastive_run.py"
DEFAULT = {"data": "s01_views:textures", "n": 10_000, "data_seed": 0, "channels": 3,
           "augment": "s01_views:augment", "head": "s02_matrix:head",
           "loss": "s03_infonce:info_nce", "trainer": "s04_train:train", "labelled": False,
           "steps": 1_000, "batch": 128, "temperature": 0.2, "lr": 3e-3, "seed": 0,
           "probe_every": 100}


def train(f, h, x, steps, augment=augment, loss=info_nce, batch=128, temperature=0.2, lr=3e-3,
          seed=0, callback=None):
    """Two views of each image in a batch, one encoder and head for all, the loss on them."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([*f.parameters(), *h.parameters()], lr=lr)
    losses = []
    for step in range(steps):
        if callback:
            callback(step)
        images = x[torch.randint(len(x), (batch,), generator=g)]
        value = loss(h(f(torch.cat([augment(images, g), augment(images, g)]))), temperature)
        opt.zero_grad()
        value.backward()
        opt.step()
        losses.append(value.item())
    if callback:
        callback(steps)
    return losses


def codes(f, x):
    """The encoder's outputs for x, 500 images at a time, without gradients."""
    f.eval()
    with torch.no_grad():
        return torch.cat([f(part) for part in x.split(500)])


def find(name):
    """A function named as module:function, the module being a step."""
    module, function = name.split(":")
    return getattr(importlib.import_module(module), function)


def trained(**changes):
    """A run's encoder, head and record from the lab cache, running it first if needed."""
    config = {**DEFAULT, **changes}
    modules = {v.split(":")[0] for v in config.values() if isinstance(v, str)}
    modules |= {"s01_views", "s02_matrix", "s03_infonce", "s04_train"}
    files = [RUN, *sorted(STEPS / f"{m}.py" for m in modules)]
    stem = f"dl24-{fingerprint(*files, ROOT / 'code/lab/probe.py', sorted(config.items()))}"
    cached_run(stem, [sys.executable, str(RUN), stem, json.dumps(config)])
    state = torch.load(cache_dir() / f"{stem}.pt", weights_only=True)  # tensors only
    f, h = encoder(config["channels"]), find(config["head"])()
    f.load_state_dict(state["encoder"])
    h.load_state_dict(state["head"])
    return f.eval(), h.eval(), json.loads((cache_dir() / f"{stem}.json").read_text())


if __name__ == "__main__":
    f, h, record = trained()
    losses = record["losses"]
    print("step   InfoNCE, mean of the 25 steps before")
    for step in (25, 100, 250, 500, 750, 1000):
        print(f"{step:4d}   {sum(losses[step - 25:step]) / 25:.3f}")
    print(f"first step {losses[0]:.4f}, last step {losses[-1]:.4f}")
