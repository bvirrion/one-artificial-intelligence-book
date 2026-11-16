"""Ch. 10's Gaussian splats: 3D Gaussians projected to the image and composited in depth
order, a dense rasteriser (every pixel against every splat) on CPU, and fits to chapter 9's
20 views of its scene, cached.

    quat_to_rot(q), covariance(scale, q) -> (n, 3, 3)
    project(means, cov, cam) -> centres (n, 2), image covariances (n, 2, 2), depths (n,)
    rasterise(centres, cov2d, depth, colour, opacity, size, order="front") -> image (3, H, W)
    Splats(n): means, log-scales, rotations, colours and opacities as parameters
    fitted(init="random", n=500, densify=False, prune=False, steps=3000, seed=0) -> model
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

NERF = Path(__file__).resolve().parents[2] / "09-neural-radiance-fields" / "steps"
sys.path.insert(0, str(NERF))
import nerf  # noqa: E402


def quat_to_rot(q):
    """Unit quaternions (n, 4), (w, x, y, z), to rotation matrices (n, 3, 3)."""
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                       -1).reshape(-1, 3, 3)


def covariance(scale, q):
    """Sigma = R S S^T R^T, S the diagonal of the scales: symmetric, never negative."""
    m = quat_to_rot(q) * scale[:, None, :]
    return m @ m.transpose(1, 2)


def project(means, cov, cam):
    """Pinhole projection of the means, and of the covariances by the Jacobian of the
    projection at each mean: Sigma' = J W Sigma W^T J^T, plus 0.3 pixel^2 of blur."""
    R = torch.as_tensor(cam.R, dtype=torch.float32)
    t = torch.as_tensor(cam.t, dtype=torch.float32)
    K = torch.as_tensor(cam.K, dtype=torch.float32)
    X = means @ R.T + t                                        # camera frame
    z = X[:, 2].clamp(min=1e-3)
    uv = X[:, :2] / z[:, None] * K[[0, 1], [0, 1]] + K[:2, 2]
    f = K[0, 0]
    J = torch.zeros(len(X), 2, 3)
    J[:, 0, 0], J[:, 1, 1] = f / z, f / z
    J[:, 0, 2], J[:, 1, 2] = -f * X[:, 0] / z ** 2, -f * X[:, 1] / z ** 2
    JW = J @ R
    return uv, JW @ cov @ JW.transpose(1, 2) + 0.3 * torch.eye(2), z


def rasterise(uv, cov2d, depth, colour, opacity, size=(32, 32), order="front",
              background=nerf.BACKGROUND):
    """Every pixel against every splat: alpha = opacity x exp(-d^T Sigma'^-1 d / 2), capped at
    0.99, composited front to back in depth order (order="back" reverses it, wrongly)."""
    w, h = size
    v, u = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    pix = torch.stack([u.flatten(), v.flatten()], -1)            # (P, 2)
    keep = depth > 0.1
    idx = torch.argsort(depth[keep], descending=order == "back")
    uv, inv = uv[keep][idx], torch.linalg.inv(cov2d[keep][idx])
    d = pix[:, None, :] - uv[None]                              # (P, n, 2)
    power = -0.5 * torch.einsum("pni,nij,pnj->pn", d, inv, d)
    alpha = (opacity[keep][idx][None] * power.exp()).clamp(max=0.99)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha], 1), 1)
    wts = trans[:, :-1] * alpha
    rgb = wts @ colour[keep][idx] + trans[:, -1:] * background
    return rgb.T.reshape(3, h, w)


class Splats(nn.Module):
    """n Gaussians: means, log-scales, rotations (quaternions), colours and opacities, the
    last two through a sigmoid; 3 + 3 + 4 + 3 + 1 = 14 numbers each."""

    def __init__(self, means, scale=0.08, linear=False):
        super().__init__()
        n, self.linear = len(means), linear
        self.means = nn.Parameter(torch.as_tensor(means, dtype=torch.float32).clone())
        start = scale if linear else float(np.log(scale))
        self.log_scale = nn.Parameter(torch.full((n, 3), start))
        self.quat = nn.Parameter(torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1))
        self.colour_logit = nn.Parameter(torch.zeros(n, 3))
        self.opacity_logit = nn.Parameter(torch.full((n,), -1.0))

    def scales(self):
        """Metres along the three axes; with linear=True the parameter is the scale itself,
        and nothing keeps it above zero."""
        return self.log_scale if self.linear else self.log_scale.exp()

    def render(self, cam, order="front"):
        uv, cov2d, z = project(self.means, covariance(self.scales(), self.quat), cam)
        self.uv = uv
        if uv.requires_grad:
            uv.retain_grad()
        return rasterise(uv, cov2d, z, torch.sigmoid(self.colour_logit),
                         torch.sigmoid(self.opacity_logit), cam.size, order)

    NAMES = ("means", "log_scale", "quat", "colour_logit", "opacity_logit")

    def tensors(self):
        return [getattr(self, name) for name in self.NAMES]

    def replace(self, keep, extra=None, opt=None):
        """Keep the rows in the mask keep, then append extra rows (a list of five tensors).
        Adam's moments follow the rows kept; the new rows start from zero."""
        for group, name, e in zip(opt.param_groups if opt else [None] * 5, self.NAMES,
                                  extra or [None] * 5, strict=True):
            old = getattr(self, name)
            rows = old.detach()[keep]
            rows = rows if e is None else torch.cat([rows, e.detach()])
            new = nn.Parameter(rows.contiguous())
            setattr(self, name, new)
            if opt is None:
                continue
            group["params"] = [new]
            state = opt.state.pop(old, None)
            if state:
                pad = len(new) - int(keep.sum())
                moments = {k: torch.cat([v[keep], v.new_zeros(pad, *v.shape[1:])])
                           for k, v in state.items() if k != "step"}
                opt.state[new] = {"step": state["step"], **moments}


def initial_points(init, n, seed):
    """Random points in the scene's box, or points on the surfaces seen by the training views
    (back-projected depths, as matched features would give), jittered by 2 cm."""
    rng = np.random.default_rng(seed)
    if init == "random":
        return rng.uniform([-1.6, -1.6, 0.0], [1.6, 1.6, 1.2], (n, 3))
    pts = []
    for cam in nerf.cameras():
        o, d = cam.rays(1)
        _, dist = nerf.cast_scene(o, d)
        hit = np.isfinite(dist)
        pts.append(o[hit] + dist[hit, None] * d[hit])
    pts = np.concatenate(pts)
    return pts[rng.choice(len(pts), n, replace=False)] + rng.normal(0, 0.02, (n, 3))


MAX = 3000                       # no more growth past this: our cap, for a CPU's memory


def densify(model, grad, opt=None, threshold=3e-5, big=0.044, seed=0):
    """Kerbl et al.'s rule, small: a splat whose mean moved on screen with an average gradient
    above the threshold is cloned if small (a copy at the same place) and split if large (two
    copies drawn from it, scales divided by 1.6)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        hot = grad > threshold
        large = model.scales().abs().max(1).values > big
        clone, split = hot & ~large, hot & large
        rows = [p.data[clone] for p in model.tensors()]
        s = model.scales()[split]
        offsets = (quat_to_rot(model.quat[split]) @ (torch.randn(len(s), 3, generator=gen)
                   * s)[..., None])[..., 0]
        shrink = s / 1.6 if model.linear else (s / 1.6).log()
        halves = [torch.cat([model.means[split] + offsets, model.means[split] - offsets]),
                  torch.cat([shrink, shrink]), model.quat[split].repeat(2, 1),
                  model.colour_logit[split].repeat(2, 1),
                  model.opacity_logit[split].repeat(2)]
        extra = [torch.cat([a, b]) for a, b in zip(rows, halves, strict=True)]
        model.replace(~split, extra, opt)
    return int(clone.sum()), int(split.sum())


def prune(model, opt=None, threshold=0.005):
    """Remove the splats whose opacity fell below the threshold."""
    with torch.no_grad():
        keep = torch.sigmoid(model.opacity_logit) >= threshold
        model.replace(keep, opt=opt)
    return int((~keep).sum())


def _stem(settings):
    key = fingerprint(Path(__file__), Path(nerf.__file__), sorted(settings.items()),
                      torch.__version__)
    return f"vrs-splats-{key}"


def _optimiser(model, lr_scale):
    return torch.optim.Adam([{"params": [model.means], "lr": 2e-3},
                             {"params": [model.log_scale], "lr": lr_scale},
                             {"params": [model.quat], "lr": 1e-2},
                             {"params": [model.colour_logit], "lr": 2e-2},
                             {"params": [model.opacity_logit], "lr": 5e-2}])


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    cams, held = nerf.cameras(), nerf.cameras(held_out=True)
    target, held_views = torch.tensor(nerf.views(cams)), nerf.views(held)
    torch.manual_seed(settings["seed"])
    gen = torch.Generator().manual_seed(settings["seed"])
    model = Splats(initial_points(settings["init"], settings["n"], settings["seed"]),
                   linear=settings["linear"])
    opt = _optimiser(model, 1e-2)
    acc, seen, history, events = torch.zeros(len(model.means)), 0, [], []
    for step in range(1, settings["steps"] + 1):
        k = int(torch.randint(0, len(cams), (1,), generator=gen))
        loss = ((model.render(cams[k]) - target[k]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        acc, seen = acc + model.uv.grad.norm(dim=1), seen + 1
        half = settings["steps"] // 2
        grow = (settings["densify"] and step % 100 == 0 and 300 <= step <= half
                and len(model.means) < MAX)
        cut = settings["prune"] and step % 100 == 0 and step >= 300
        if grow or cut:
            born = densify(model, acc / seen, opt, seed=step) if grow else (0, 0)
            gone = prune(model, opt) if cut else 0
            events.append([step, *born, gone, len(model.means)])
            acc, seen = torch.zeros(len(model.means)), 0
        if step % 250 == 0:
            with torch.no_grad():
                held_psnr = np.mean([nerf.psnr(model.render(c).numpy(), v)
                                     for c, v in zip(held, held_views, strict=True)])
            history.append([step, 10 * np.log10(1 / loss.item()), float(held_psnr),
                            len(model.means)])
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "events": events, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def fitted(init="random", n=500, densify=False, prune=False, steps=3000, seed=0,
           linear=False):
    settings = {"init": init, "n": n, "densify": densify, "prune": prune, "steps": steps,
                "seed": seed, "linear": linear}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    state = torch.load(cache / f"{stem}.pt", weights_only=True)
    model = Splats(state["means"], linear=linear)
    model.load_state_dict(state)
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.events, model.seconds = (report["history"], report["events"],
                                                  report["seconds"])
    return model


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
