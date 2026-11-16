"""Figures of ch. 9: ray.csv (the known field along s02's ray: density and weight per sample),
renders.png (held-out view 0: the truth and the fields with L = 0, 2, 6 and 10), curves.csv
(held-out PSNR against step, L = 0 and L = 6) and spectral.csv (the raw-input MLP's fit of
the 1D signal after 100, 1,000 and 5,000 steps)."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
SCALE = 5

if __name__ == "__main__":
    from nerf import all_rays, cameras, composite, render, samples, trained, two_spheres, views
    OUT.mkdir(parents=True, exist_ok=True)
    o, d = all_rays([cameras()[0]])
    ray = 16 * 32 + 12
    t = samples(1, 64)
    sigma, rgb = two_spheres(o[ray] + t[0, :, None] * d[ray])
    _, w = composite(sigma[None], rgb[None], t)
    rows = ["t,density,weight"] + [f"{a:.4f},{s:.1f},{x:.4f}" for a, s, x
                                   in zip(t[0].tolist(), sigma.tolist(), w[0].tolist(), strict=True)]
    (OUT / "ray.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    cam = cameras(held_out=True)[0]
    tiles = [views([cam])[0]] + [render(trained(L=L), cam) for L in (0, 2, 6, 10)]
    big = [np.kron(np.clip(a, 0, 1), np.ones((1, SCALE, SCALE))).transpose(1, 2, 0) for a in tiles]
    gap = np.ones((32 * SCALE, 6, 3))
    strip = np.concatenate([x for b in big for x in (b, gap)][:-1], 1)
    Image.fromarray((strip * 255).round().astype(np.uint8)).save(OUT / "renders.png")
    hist = {L: trained(L=L).history for L in (0, 6)}
    rows = ["step,raw,fourier"] + [f"{a[0]},{a[2]:.2f},{b[2]:.2f}" for a, b in zip(hist[0], hist[6], strict=True)]
    (OUT / "curves.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    torch.manual_seed(0)
    x = torch.linspace(0, 1, 256)[:, None]
    y = torch.sin(2 * torch.pi * x) + 0.5 * torch.sin(16 * torch.pi * x)
    net = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    fits = {}
    for step in range(1, 5001):
        loss = ((net(x * 2 - 1) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (100, 1000, 5000):
            with torch.no_grad():
                fits[step] = net(x * 2 - 1)[:, 0].tolist()
    pairs = enumerate(zip(x[:, 0].tolist(), y[:, 0].tolist(), strict=True))
    rows = ["x,target,s100,s1000,s5000"] + [f"{a:.4f},{b:.4f},{fits[100][i]:.4f},{fits[1000][i]:.4f},"
                                            f"{fits[5000][i]:.4f}" for i, (a, b) in pairs]
    (OUT / "spectral.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    print((OUT / "curves.csv").read_text(encoding="utf8"))
