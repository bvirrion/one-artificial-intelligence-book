"""A fit like splats.fitted's (500 splats from surface points, 3,000 steps), with two options
the exercises need: a penalty on long thin splats, and extra training cameras. Not cached:
each call trains, about 3 minutes on one thread."""
import _load  # noqa: F401
import numpy as np
import torch
from lab.camera import ring
from splats import Splats, _optimiser, initial_points, nerf

ABOVE = ring(5, 1.5, 4.0, (0, 0, 0.4), nerf.F, nerf.SIZE)                      # s12's views
ABOVE_TRAIN = ring(5, 1.5, 4.0, (0, 0, 0.4), nerf.F, nerf.SIZE, start=np.pi / 5)


def fit(penalty=0.0, extra=(), steps=3000, seed=0):
    torch.set_num_threads(1)
    cams = nerf.cameras() + list(extra)
    target = torch.tensor(nerf.views(cams))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Splats(initial_points("surface", 500, seed))
    opt = _optimiser(model, 1e-2)
    for _ in range(steps):
        k = int(torch.randint(0, len(cams), (1,), generator=gen))
        loss = ((model.render(cams[k]) - target[k]) ** 2).mean()
        if penalty:
            s = model.log_scale
            loss = loss + penalty * torch.relu(s.max(1).values - s.min(1).values - np.log(10)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def report(name, model):
    scores = {}
    for where, cams in (("ring", nerf.cameras(held_out=True)), ("above", ABOVE)):
        with torch.no_grad():
            scores[where] = np.mean([nerf.psnr(model.render(c).numpy(), v)
                                     for c, v in zip(cams, nerf.views(cams), strict=True)])
    s = np.sort(model.scales().detach().numpy(), 1)
    ratio = s[:, 2] / s[:, 0]
    print(f"{name}: held-out on the ring {scores['ring']:.1f} dB, from above {scores['above']:.1f} dB;"
          f" axis ratio median {np.median(ratio):.1f}, above 10: {(ratio > 10).mean():.0%}")
