"""Ch. 9's radiance fields: the scene (two spheres and a box on a chequered floor) and its
cameras, volume rendering along rays, a known field of two spheres, and a small NeRF trained
on 20 generated views (cached).

    SCENE, cameras(held_out=False), views(cams) -> images (n, 3, H, W)
    samples(n_rays, n, rule, rng) -> distances t (n_rays, n), in [NEAR, FAR]
    composite(sigma, rgb, t, background) -> colours (n_rays, 3), weights (n_rays, n)
    two_spheres(points) -> density, colour: the known field
    Field(L, view): an MLP on Fourier-encoded inputs -> density, colour
    trained(L=6, view=False, rule="stratified", steps=4000, seed=0) -> model (.history)
    render(model, cam, n=32, rule="midpoint") -> image (3, H, W); psnr(a, b)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab import camera as labcamera
from lab.camera import LIGHT, SKY, Scene, cast, ring
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

SCENE = Scene(spheres=[((-0.5, 0.3, 0.6), 0.6, (0.85, 0.25, 0.2), 0.8),
                       ((0.6, -0.4, 0.4), 0.4, (0.2, 0.45, 0.85), 0.0)],
              boxes=[((-0.3, -1.1, 0.0), (0.4, -0.6, 0.7), (0.3, 0.7, 0.3))], floor=False)
NEAR, FAR, SIZE, F = 1.0, 7.5, (32, 32), 36.0
BACKGROUND = torch.tensor(SKY, dtype=torch.float32)
HALF, SQUARE = 2.0, 0.4                     # a floor 4 m square, of squares 40 cm on a side


def cameras(held_out=False):
    """20 training cameras on a ring 4 m out and 1.6 m up; 5 held out, between them."""
    if held_out:
        return ring(5, 4.0, 1.6, (0, 0, 0.4), F, SIZE, start=np.pi / 20 + 0.1)
    return ring(20, 4.0, 1.6, (0, 0, 0.4), F, SIZE)


def cast_scene(origins, dirs, scene=SCENE):
    """The lab's ray caster, plus a finite chequered floor at z = 0; beyond it, sky."""
    rgb, best = cast(scene, origins, dirs)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dirs[:, 2] < 0, -origins[:, 2] / dirs[:, 2], np.inf)
    p = origins + np.where(np.isfinite(t), t, 0.0)[:, None] * dirs
    m = (t > 1e-6) & (t < best) & (np.abs(p[:, 0]) < HALF) & (np.abs(p[:, 1]) < HALF)
    dark = ((np.floor(p[m, 0] / SQUARE) + np.floor(p[m, 1] / SQUARE)) % 2)[:, None] > 0
    rgb[m] = np.where(dark, [0.35, 0.3, 0.25], [0.9, 0.85, 0.75]) * (0.3 + 0.7 * LIGHT[2])
    best[m] = t[m]
    return rgb, best


def views(cams, scene=SCENE, s=2):
    """Each camera's image of the scene, s x s rays per pixel averaged: (n, 3, H, W)."""
    out = []
    for c in cams:
        w, h = c.size
        rgb, _ = cast_scene(*c.rays(s), scene)
        out.append(rgb.reshape(h, s, w, s, 3).mean((1, 3)).transpose(2, 0, 1))
    return np.stack(out).astype(np.float32)


def all_rays(cams):
    o, d = zip(*(c.rays(1) for c in cams), strict=True)
    return (torch.tensor(np.concatenate(o), dtype=torch.float32),
            torch.tensor(np.concatenate(d), dtype=torch.float32))


def samples(n_rays, n, rule="midpoint", gen=None):
    """n distances per ray in [NEAR, FAR]: bin midpoints, or one uniform draw per bin."""
    edges = torch.linspace(NEAR, FAR, n + 1)
    lo, width = edges[:-1], edges[1:] - edges[:-1]
    if rule == "stratified":
        return lo + width * torch.rand(n_rays, n, generator=gen)
    return (lo + width / 2).expand(n_rays, n)


def composite(sigma, rgb, t, background=BACKGROUND):
    """Alpha compositing: alpha_i = 1 - exp(-sigma_i delta_i), weight_i = T_i alpha_i with
    T_i the product of (1 - alpha_j) before i; what is left shows the background."""
    delta = torch.cat([t[:, 1:] - t[:, :-1], FAR - t[:, -1:] + 1e-3], 1)
    alpha = 1 - torch.exp(-sigma * delta)
    keep = torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-10], 1)
    trans = torch.cumprod(keep, 1)[:, :-1]
    w = trans * alpha
    return (w[..., None] * rgb).sum(1) + (1 - w.sum(1, keepdim=True)) * background, w


def two_spheres(points, density=40.0):
    """The known field: density inside the two spheres of SCENE, each sphere's flat colour."""
    sigma = torch.zeros(points.shape[:-1])
    rgb = torch.zeros(*points.shape[:-1], 3)
    for centre, r, colour, _ in SCENE.spheres:
        inside = (points - torch.tensor(centre)).norm(dim=-1) < r
        sigma[inside] = density
        rgb[inside] = torch.tensor(colour)
    return sigma, rgb


def encode(x, L):
    """x and sin(2^k pi x), cos(2^k pi x) for k < L, on coordinates scaled into [-1, 1]."""
    if L == 0:
        return x
    k = 2.0 ** torch.arange(L) * torch.pi
    a = x[..., None] * k                                        # (..., 3, L)
    return torch.cat([x, a.sin().flatten(-2), a.cos().flatten(-2)], -1)


class Field(nn.Module):
    """Four layers of 128 on the encoded position; density from the last, colour from the last
    and, with view=True, the encoded direction (L = 4)."""

    def __init__(self, L=6, view=False, width=128):
        super().__init__()
        self.L, self.view = L, view
        self.trunk = nn.Sequential(nn.Linear(3 + 6 * L, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU())
        self.sigma = nn.Linear(width, 1)
        self.colour = nn.Sequential(nn.Linear(width + (27 if view else 0), 64), nn.ReLU(),
                                    nn.Linear(64, 3))

    def forward(self, points, dirs):
        h = self.trunk(encode(points / 2.0, self.L))
        sigma = nn.functional.softplus(self.sigma(h)[..., 0] - 1.0)
        if self.view:
            h = torch.cat([h, encode(dirs, 4).expand(*h.shape[:-1], 27)], -1)
        return sigma, torch.sigmoid(self.colour(h))


def march(model, o, d, n=48, rule="midpoint", gen=None):
    """Colours of the rays (o, d) through a field with n samples by `rule`; with
    rule="hierarchical", n/2 stratified samples set a density for n/2 more."""
    if rule == "hierarchical":
        t = samples(len(o), n // 2, "stratified", gen)
        with torch.no_grad():
            _, w = composite(*model(o[:, None] + t[..., None] * d[:, None], d[:, None]), t)
        t = torch.sort(torch.cat([t, inverse_cdf(t, w, n // 2, gen)], 1), 1).values
    else:
        t = samples(len(o), n, rule, gen)
    return composite(*model(o[:, None] + t[..., None] * d[:, None], d[:, None]), t)


def inverse_cdf(t, w, n, gen=None):
    """n distances drawn in proportion to the weights w at t: inverse CDF of a piecewise
    constant density over the bins around each sample."""
    pdf = (w + 1e-5) / (w + 1e-5).sum(1, keepdim=True)
    cdf = torch.cat([torch.zeros_like(pdf[:, :1]), pdf.cumsum(1)], 1)
    u = torch.rand(len(t), n, generator=gen)
    i = torch.searchsorted(cdf, u, right=True).clamp(1, t.shape[1])
    mid = (t[:, 1:] + t[:, :-1]) / 2
    ends = torch.ones_like(mid[:, :1])
    edges = torch.cat([ends * NEAR, mid, ends * FAR], 1)
    lo, hi = edges.gather(1, i - 1), edges.gather(1, i)
    c0, c1 = cdf.gather(1, i - 1), cdf.gather(1, i)
    return lo + (u - c0) / (c1 - c0).clamp(min=1e-8) * (hi - lo)


def render(model, cam, n=48, rule="midpoint", seed=0):
    o, d = all_rays([cam])
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        rgb, _ = march(model, o, d, n, rule, gen)
    w, h = cam.size
    return rgb.T.reshape(3, h, w).numpy()


def psnr(a, b):
    return float(10 * np.log10(1.0 / np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _stem(settings):
    key = fingerprint(Path(__file__), Path(labcamera.__file__), sorted(settings.items()),
                      torch.__version__)
    return f"vrs-nerf-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    cams, held = cameras(), cameras(held_out=True)
    target = torch.tensor(views(cams)).permute(0, 2, 3, 1).reshape(-1, 3)
    held_views = views(held)
    o, d = all_rays(cams)
    torch.manual_seed(settings["seed"])
    model = Field(settings["L"], settings["view"])
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    gen = torch.Generator().manual_seed(settings["seed"])
    rule = "stratified" if settings["rule"] == "stratified" else settings["rule"]
    history = []
    for step in range(1, settings["steps"] + 1):
        i = torch.randint(0, len(o), (256,), generator=gen)
        rgb, _ = march(model, o[i], d[i], 48, rule, gen)
        loss = ((rgb - target[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            r = "hierarchical" if rule == "hierarchical" else "midpoint"
            held_psnr = np.mean([psnr(render(model, c, rule=r), v)
                                 for c, v in zip(held, held_views, strict=True)])
            history.append([step, 10 * np.log10(1 / loss.item()), float(held_psnr)])
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(L=6, view=False, rule="stratified", steps=4000, seed=0):
    settings = {"L": L, "view": view, "rule": rule, "steps": steps, "seed": seed}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = Field(L, view)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
