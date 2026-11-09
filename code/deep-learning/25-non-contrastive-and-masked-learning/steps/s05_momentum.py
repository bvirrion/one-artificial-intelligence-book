import copy

import torch
from s01_detector import negative_cosine
from s01_views import augment
from s02_matrix import encoder
from s02_simsiam import predictor, projector, trained
from torch import nn


def byol(config, x, monitor):
    """The target is a second network whose weights trail the online one's."""
    f, g = encoder(3, config["seed"]), projector(config["output_bn"], config["seed"])
    h, online = predictor(config["seed"]), nn.Sequential(f, g)
    target = copy.deepcopy(online).requires_grad_(False)
    opt = torch.optim.Adam([*online.parameters(), *h.parameters()], lr=config["lr"])
    gen, losses = torch.Generator().manual_seed(config["seed"]), []
    for step in range(config["steps"]):
        monitor(step, f, g)
        images = x[torch.randint(len(x), (config["batch"],), generator=gen)]
        v1, v2 = augment(images, gen), augment(images, gen)
        with torch.no_grad():
            t1, t2 = target(v1), target(v2)
        loss = (negative_cosine(h(online(v1)), t2) + negative_cosine(h(online(v2)), t1)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():  # target <- tau * target + (1 - tau) * online
            for t, o in zip(target.parameters(), online.parameters(), strict=True):
                t.lerp_(o, 1 - config["tau"])
        losses.append(loss.item())
    monitor(config["steps"], f, g)
    return {"encoder": f, "projector": g, "predictor": h, "target": target}, losses


if __name__ == "__main__":
    _, record = trained(trainer="s05_momentum:byol", tau=0.99)
    spreads = dict(record["spreads"])
    print(f"BYOL, tau 0.99, 1000 steps in {record['seconds']:.0f} s")
    print("step    loss   spread   probe")
    for step, accuracy in record["probes"]:
        loss = sum(record["losses"][step - 25:step]) / 25 if step else float("nan")
        print(f"{step:4d}  {loss:6.3f}   {spreads[step]:.4f}   {accuracy:.3f}")
