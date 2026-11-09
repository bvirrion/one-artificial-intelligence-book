import json
import sys
from pathlib import Path

import torch
from lab.runcache import ROOT, cache_dir, cached_run, fingerprint
from s01_detector import CHAPTER_24, negative_cosine
from s01_views import augment
from s02_matrix import encoder
from torch import nn

STEPS = Path(__file__).resolve().parent
RUN = STEPS.parent / "siamese_run.py"
DEFAULT = {"trainer": "s02_simsiam:simsiam", "stop": True, "output_bn": False,
           "predictor": True, "steps": 1_000, "batch": 128, "lr": 3e-3, "seed": 0,
           "every": 10, "probe_every": 100}


def projector(output_bn=False, seed=0):
    """128 to 128 to 64, batch norm on the hidden layer, and on the output if asked."""
    torch.manual_seed(seed + 1)
    end = [nn.BatchNorm1d(64)] if output_bn else []
    hidden = [nn.Linear(128, 128), nn.BatchNorm1d(128), nn.ReLU()]
    return nn.Sequential(*hidden, nn.Linear(128, 64), *end)


def predictor(seed=0):
    """64 to 32 to 64: from one view's output, a guess at the other's."""
    torch.manual_seed(seed + 2)
    return nn.Sequential(nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 64))


def simsiam(config, x, monitor):
    """Two views through one encoder and projector; each predicts the other, held still."""
    f, g = encoder(3, config["seed"]), projector(config["output_bn"], config["seed"])
    h = predictor(config["seed"]) if config["predictor"] else nn.Identity()
    nets = {"encoder": f, "projector": g, "predictor": h}
    weights = [p for net in nets.values() for p in net.parameters()]
    opt = torch.optim.Adam(weights, lr=config["lr"])
    gen, losses = torch.Generator().manual_seed(config["seed"]), []
    for step in range(config["steps"]):
        monitor(step, f, g)
        images = x[torch.randint(len(x), (config["batch"],), generator=gen)]
        z1, z2 = g(f(augment(images, gen))), g(f(augment(images, gen)))
        t1, t2 = (z1.detach(), z2.detach()) if config["stop"] else (z1, z2)  # stop-gradient
        loss = (negative_cosine(h(z1), t2) + negative_cosine(h(z2), t1)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    monitor(config["steps"], f, g)
    return nets, losses


def trained(**changes):
    """A run's weights and record from the lab cache, running it first if needed."""
    config = {**DEFAULT, **changes}
    mine = {config["trainer"].split(":")[0], "s01_detector", "s02_simsiam"}
    files = [RUN, *sorted(STEPS / f"{m}.py" for m in mine), ROOT / "code/lab/probe.py"]
    reused = ("s01_views", "s02_matrix", "s04_train", "s05_probe")
    files += [CHAPTER_24 / f"{m}.py" for m in reused]
    stem = f"dl25-{fingerprint(*files, sorted(config.items()))}"
    cached_run(stem, [sys.executable, str(RUN), stem, json.dumps(config)])
    state = torch.load(cache_dir() / f"{stem}.pt", weights_only=True)  # tensors only
    return state, json.loads((cache_dir() / f"{stem}.json").read_text())


def networks(**changes):
    """A run's encoder and projector, ready to use, and its record."""
    state, record = trained(**changes)
    f, g = encoder(), projector(record["config"]["output_bn"])
    f.load_state_dict(state["encoder"])
    g.load_state_dict(state["projector"])
    return f.eval(), g.eval(), record


if __name__ == "__main__":
    _, record = trained()
    print(f"SimSiam, {DEFAULT['steps']} steps in {record['seconds']:.0f} s")
    print("step    loss   spread   probe")
    spreads = dict(record["spreads"])
    for step, accuracy in record["probes"]:
        loss = sum(record["losses"][step - 25:step]) / 25 if step else float("nan")
        print(f"{step:4d}  {loss:6.3f}   {spreads[step]:.4f}   {accuracy:.3f}")
