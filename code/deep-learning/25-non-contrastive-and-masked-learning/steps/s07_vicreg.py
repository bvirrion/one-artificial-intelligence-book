import torch
from s01_detector import spread
from s01_views import augment, textures
from s02_matrix import encoder
from s02_simsiam import networks, projector
from torch.nn import functional as F


def variance(z):
    """A hinge on each dimension's spread over the batch, pushing it up to 1."""
    return F.relu(1 - (z.var(0) + 1e-4).sqrt()).mean()


def covariance(z):
    """The squared covariances between different dimensions, summed, over the dimension."""
    c = torch.cov(z.T)
    return (c - torch.diag(c.diagonal())).pow(2).sum() / z.shape[1]


def vicreg_loss(z1, z2):
    spread_out = (variance(z1) + variance(z2)) / 2
    return 25 * F.mse_loss(z1, z2) + 25 * spread_out + covariance(z1) + covariance(z2)


def vicreg(config, x, monitor):
    """No predictor and no stop-gradient: the loss itself forbids a constant."""
    f, g = encoder(3, config["seed"]), projector(config["output_bn"], config["seed"])
    opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr=config["lr"])
    gen, losses = torch.Generator().manual_seed(config["seed"]), []
    for step in range(config["steps"]):
        monitor(step, f, g)
        images = x[torch.randint(len(x), (config["batch"],), generator=gen)]
        loss = vicreg_loss(g(f(augment(images, gen))), g(f(augment(images, gen))))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    monitor(config["steps"], f, g)
    return {"encoder": f, "projector": g}, losses


def directions(z, share=0.99):
    """How many directions hold `share` of the variance of the normalised rows of z."""
    variances = torch.linalg.eigvalsh(torch.cov(F.normalize(z, dim=1).double().T)).flip(0)
    return int((variances.cumsum(0) / variances.sum() < share).sum()) + 1


if __name__ == "__main__":
    fixed, _ = textures(500, seed=5)
    runs = {"SimSiam": {}, "BYOL, tau 0.99": {"trainer": "s05_momentum:byol", "tau": 0.99},
            "VICReg": {"trainer": "s07_vicreg:vicreg"}, "SimSiam, no stop": {"stop": False}}
    print("                 spread   probe   directions for 99%: head (64)  encoder (128)")
    for name, changes in runs.items():
        f, g, record = networks(**changes)
        with torch.no_grad():
            h = f(fixed)
            z = g(h)
        probe, head, body = record["probes"][-1][1], directions(z), directions(h)
        print(f"{name:16s} {spread(z):.4f}   {probe:.3f}   {head:29d}  {body:13d}")
