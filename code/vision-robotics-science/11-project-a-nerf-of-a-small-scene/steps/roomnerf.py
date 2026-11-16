"""Ch. 11's project: a NeRF of a small room, trained on one CPU thread against a time budget.

    ROOM, cameras(low, high), held_out() -> lab cameras; views(cams) -> images (n, 3, 64, 64)
    span(o, d) -> where each ray enters and leaves the room's box
    Field(L): ch. 9's field; march(model, o, d, grid=None) -> colours, weights
    Grid(): a coarse occupancy grid that skips empty space
    activation_bytes(n_rays) and CAP: what one training step holds in memory
    perturb(cams, degrees, seed): the poses a trainer believes, each turned by `degrees`
    trained(**settings) -> model (.history, .seconds, .settings); render(model, cam); psnr(a, b)
    surfaces(cam) -> the surface each pixel sees, as an index into SURFACES
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lab import camera as labcamera
from lab.camera import LIGHT, SKY, Camera, Scene, cast, look_at, ring
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

TOP = 0.76                                                  # the table top's height, metres
TABLE = ((-0.6, -0.4, 0.72), (0.6, 0.4, TOP))
LEGS = [((x - 0.03, y - 0.03, 0.0), (x + 0.03, y + 0.03, 0.72))
        for x in (-0.54, 0.54) for y in (-0.34, 0.34)]
SPHERE = ((-0.3, 0.12, TOP + 0.15), 0.15, (0.85, 0.25, 0.2), 0.0)
BLOCK = ((0.12, -0.28, TOP), (0.38, -0.04, TOP + 0.24), (0.2, 0.45, 0.85))
ROOM = Scene(spheres=[SPHERE], boxes=[(*TABLE, (0.55, 0.4, 0.25))]
             + [(*leg, (0.3, 0.22, 0.15)) for leg in LEGS] + [BLOCK], floor=False)
SURFACES = ["sky", "floor", "table top", "legs, edge", "sphere", "block"]
TARGET, F, SIZE = (0.0, 0.0, 0.6), 100.0, (64, 64)
LOW, HIGH = np.array([-1.7, -1.7, -0.1]), np.array([1.7, 1.7, 1.3])   # the room's box
HALF, SQUARE = 1.6, 0.4                                     # the floor and its squares
BACKGROUND = torch.tensor(SKY, dtype=torch.float32)
CAP = 1.5e9                                                 # bytes one training step may hold


def cameras(low=40, high=0, lift=0.35):
    """`low` cameras on a ring 3 m out, `lift` above the point they look at (0.95 m up by
    default); `high` more on a ring 2.6 m out, 2.2 m up."""
    cams = ring(low, 3.0, lift, TARGET, F, SIZE)
    return cams + (ring(high, 2.6, 1.6, TARGET, F, SIZE, start=np.pi / high) if high else [])


def held_out():
    """The acceptance camera, 2.83 m from the table at 45 degrees up, and four ring cameras
    between the training ones."""
    eye = np.asarray(TARGET) + [2.0 * np.cos(0.7), 2.0 * np.sin(0.7), 2.0]
    above = Camera(labcamera.intrinsics(F, SIZE), *look_at(eye, TARGET), SIZE)
    return {"above": [above], "ring": ring(4, 3.0, 0.35, TARGET, F, SIZE, start=np.pi / 40 + 0.3)}


def _top_hits(origins, dirs, best):
    """Rays whose nearest hit is the table's upper face."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dirs[:, 2] < 0, (TOP - origins[:, 2]) / dirs[:, 2], np.inf)
    p = origins + np.where(np.isfinite(t), t, 0.0)[:, None] * dirs
    inside = (np.abs(p[:, 0]) < 0.6) & (np.abs(p[:, 1]) < 0.4)
    with np.errstate(invalid="ignore"):
        return inside & (np.abs(t - best) < 1e-6), p


def cast_room(origins, dirs, scene=ROOM):
    """The lab's ray caster, plus a finite chequered floor and a table top in two woods."""
    rgb, best = cast(scene, origins, dirs)
    lit = 0.3 + 0.7 * LIGHT[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dirs[:, 2] < 0, -origins[:, 2] / dirs[:, 2], np.inf)
    p = origins + np.where(np.isfinite(t), t, 0.0)[:, None] * dirs
    m = (t > 1e-6) & (t < best) & (np.abs(p[:, 0]) < HALF) & (np.abs(p[:, 1]) < HALF)
    dark = ((np.floor(p[m, 0] / SQUARE) + np.floor(p[m, 1] / SQUARE)) % 2)[:, None] > 0
    rgb[m] = np.where(dark, [0.35, 0.3, 0.25], [0.9, 0.85, 0.75]) * lit
    best[m] = t[m]
    top, q = _top_hits(origins, dirs, best)
    stripe = (np.floor(q[top, 0] / 0.15) % 2)[:, None] > 0
    rgb[top] = np.where(stripe, [0.75, 0.55, 0.3], [0.45, 0.28, 0.15]) * lit
    return rgb, best


def views(cams, s=2):
    """Each camera's image of the room, s x s rays per pixel averaged: (n, 3, H, W)."""
    out = []
    for c in cams:
        w, h = c.size
        rgb, _ = cast_room(*c.rays(s))
        out.append(rgb.reshape(h, s, w, s, 3).mean((1, 3)).transpose(2, 0, 1))
    return np.stack(out).astype(np.float32)


def surfaces(cam):
    """For each pixel of cam, the index in SURFACES of what its centre ray hits."""
    o, d = cam.rays(1)
    label = np.zeros(len(d), dtype=int)
    best = np.full(len(d), np.inf)
    black = (0.0, 0.0, 0.0)
    parts = [(3, Scene(boxes=[(*TABLE, black)] + [(*g, black) for g in LEGS], floor=False)),
             (4, Scene(spheres=[SPHERE], floor=False)), (5, Scene(boxes=[(*BLOCK[:2], black)], floor=False))]
    for k, part in parts:
        _, t = cast(part, o, d)
        label[t < best], best = k, np.minimum(best, t)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[:, 2] < 0, -o[:, 2] / d[:, 2], np.inf)
    p = o + np.where(np.isfinite(t), t, 0.0)[:, None] * d
    floor = (t < best) & (np.abs(p[:, 0]) < HALF) & (np.abs(p[:, 1]) < HALF)
    label[floor], best[floor] = 1, t[floor]
    top, _ = _top_hits(o, d, best)
    label[top] = 2
    w, h = cam.size
    return label.reshape(h, w)


def all_rays(cams):
    """Origins, directions and the camera index of every pixel's centre ray."""
    o, d = zip(*(c.rays(1) for c in cams), strict=True)
    index = np.repeat(np.arange(len(cams)), [len(x) for x in o])
    return (torch.tensor(np.concatenate(o), dtype=torch.float32),
            torch.tensor(np.concatenate(d), dtype=torch.float32), torch.tensor(index))


def span(o, d):
    """Distances where each ray enters and leaves the room's box, and whether it meets it."""
    low, high = torch.tensor(LOW, dtype=torch.float32), torch.tensor(HIGH, dtype=torch.float32)
    inv = 1.0 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t1, t2 = (low - o) * inv, (high - o) * inv
    near = torch.minimum(t1, t2).amax(1).clamp(min=0.0)
    far = torch.maximum(t1, t2).amin(1)
    return near, far, far > near


def encode(x, L, alpha=None):
    """x and sin(2^k pi x), cos(2^k pi x) for k < L; with alpha, band k is weighted by
    (1 - cos(pi clamp(alpha - k, 0, 1))) / 2, BARF's coarse-to-fine schedule."""
    if L == 0:
        return x
    k = 2.0 ** torch.arange(L) * torch.pi
    a = x[..., None] * k                                        # (..., 3, L)
    s, c = a.sin(), a.cos()
    if alpha is not None:
        w = (1 - torch.cos(torch.pi * (alpha - torch.arange(L)).clamp(0, 1))) / 2
        s, c = s * w, c * w
    return torch.cat([x, s.flatten(-2), c.flatten(-2)], -1)


class Field(nn.Module):
    """Ch. 9's field: four layers of 128 on the encoded position, density and colour."""

    def __init__(self, L=6, width=128):
        super().__init__()
        self.L, self.alpha = L, None
        self.trunk = nn.Sequential(nn.Linear(3 + 6 * L, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU())
        self.sigma = nn.Linear(width, 1)
        self.colour = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, points):
        centre, half = torch.tensor((LOW + HIGH) / 2), torch.tensor((HIGH - LOW) / 2)
        h = self.trunk(encode((points - centre.float()) / half.float(), self.L, self.alpha))
        sigma = nn.functional.softplus(self.sigma(h)[..., 0] - 1.0)
        return sigma, torch.sigmoid(self.colour(h))


class Grid:
    """A res^3 occupancy grid over the room's box: a sample in an empty cell is not evaluated."""

    def __init__(self, res=32):
        self.res, self.occupied = res, torch.ones(res, res, res, dtype=torch.bool)

    def cells(self, points):
        low, high = torch.tensor(LOW, dtype=torch.float32), torch.tensor(HIGH, dtype=torch.float32)
        i = ((points - low) / (high - low) * self.res).long().clamp(0, self.res - 1)
        return i[..., 0], i[..., 1], i[..., 2]

    @torch.no_grad()
    def update(self, model, gen, threshold=0.5):
        """Cells whose density at a random point inside exceeds `threshold`, grown by one cell."""
        r = self.res
        ijk = torch.stack(torch.meshgrid(*[torch.arange(r)] * 3, indexing="ij"), -1).reshape(-1, 3)
        u = (ijk + torch.rand(len(ijk), 3, generator=gen)) / r
        points = torch.tensor(LOW, dtype=torch.float32) + u * torch.tensor(HIGH - LOW, dtype=torch.float32)
        sigma = torch.cat([model(p)[0] for p in points.split(8192)])
        hot = (sigma > threshold).float().reshape(1, 1, r, r, r)
        self.occupied = nn.functional.max_pool3d(hot, 3, 1, 1)[0, 0] > 0
        return float(self.occupied.float().mean())


def march(model, o, d, n=48, gen=None, grid=None, stratified=True):
    """Colours and weights of rays (o, d) with n samples in the room's box; a ray that misses
    the box shows the background. With a grid, samples in empty cells get zero density and
    are never evaluated. Returns colours (r, 3), weights (r, n) and the evaluated fraction."""
    near, far, hit = span(o, d)
    far = torch.where(hit, far, near + 1e-3)
    u = torch.rand(len(o), n, generator=gen) if stratified else torch.full((len(o), n), 0.5)
    t = near[:, None] + (far - near)[:, None] * (torch.arange(n) + u) / n
    points = o[:, None] + t[..., None] * d[:, None]
    keep = hit[:, None].expand(-1, n).clone()
    if grid is not None:
        keep &= grid.occupied[grid.cells(points)]
    sigma = torch.zeros(len(o), n)
    rgb = torch.zeros(len(o), n, 3)
    if keep.any():
        s, c = model(points[keep])
        sigma = sigma.index_put((keep,), s)
        rgb = rgb.index_put((keep,), c)
    delta = (far - near)[:, None] / n * torch.ones(1, n)
    alpha = 1 - torch.exp(-sigma * delta)
    trans = torch.cumprod(torch.cat([torch.ones(len(o), 1), 1 - alpha + 1e-10], 1), 1)[:, :-1]
    w = trans * alpha
    colour = (w[..., None] * rgb).sum(1) + (1 - w.sum(1, keepdim=True)) * BACKGROUND
    return colour, w, float(keep.float().mean())


def render(model, cam, grid=None, n=48):
    """The field's image (3, H, W) from cam, by midpoint samples, in chunks of 1,024 rays."""
    o, d, _ = all_rays([cam])
    with torch.no_grad():
        rgb = torch.cat([march(model, a, b, n, grid=grid, stratified=False)[0]
                         for a, b in zip(o.split(1024), d.split(1024), strict=True)])
    w, h = cam.size
    return rgb.T.reshape(3, h, w).numpy()


def psnr(a, b):
    return float(10 * np.log10(1.0 / np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def activation_bytes(n_rays, n=48, L=6, width=128):
    """Bytes of activations one step keeps for the backward pass: per sample point, the encoded
    input, two tensors per hidden layer and the colour head, as float32."""
    per_point = (3 + 6 * L) + 2 * 4 * width + 2 * 64 + 3 + 8
    return n_rays * n * per_point * 4


def rotation(w):
    """Rotation matrices (k, 3, 3) from axis-angle vectors w (k, 3), by Rodrigues' formula."""
    theta = w.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = w / theta
    K = torch.zeros(len(w), 3, 3)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - K.transpose(1, 2)
    s, c = theta.sin()[..., None], theta.cos()[..., None]
    return torch.eye(3) + s * K + (1 - c) * K @ K


def perturb(cams, degrees, seed=0):
    """Each camera turned about its own centre by `degrees`, about a random axis."""
    rng = np.random.default_rng(seed)
    out = []
    for c in cams:
        axis = rng.normal(size=3)
        w = torch.tensor(axis / np.linalg.norm(axis) * np.radians(degrees), dtype=torch.float32)
        R = rotation(w[None])[0].double().numpy() @ c.R
        centre = -c.R.T @ c.t
        out.append(Camera(c.K, R, -R @ centre, c.size))
    return out


def angle_between(a, b):
    """Degrees between two cameras' orientations."""
    cos = (np.trace(a.R.T @ b.R) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


DEFAULTS = {"low": 40, "high": 0, "lift": 0.35, "L": 6, "reg": 0.0, "grid": False, "noise": 0.0,
            "refine": False, "steps": 3500, "batch": 512, "seed": 0}


def _stem(settings):
    key = fingerprint(Path(__file__), Path(labcamera.__file__), sorted(settings.items()),
                      torch.__version__)
    return f"vrs-room-{key}"


def _evaluate(model, held, truth, grid):
    return {k: float(np.mean([psnr(render(model, c, grid), v) for c, v in zip(cams, truth[k], strict=True)]))
            for k, cams in held.items()}


def _train(settings):
    """The trainer: Adam on batches of rays, the clock running only on training steps, a
    checkpoint every 500 steps that a killed run resumes from, held-out PSNR every 500."""
    torch.set_num_threads(1)
    s = settings
    if activation_bytes(s["batch"], L=s["L"]) > CAP:
        raise SystemExit(f"batch of {s['batch']} rays over the {CAP / 1e9:.1f} GB cap")
    cams = cameras(s["low"], s["high"], s["lift"])
    target = torch.tensor(views(cams)).permute(0, 2, 3, 1).reshape(-1, 3)
    believed = perturb(cams, s["noise"], s["seed"]) if s["noise"] else cams
    o, d, index = all_rays(believed)
    held = held_out()
    truth = {k: views(v) for k, v in held.items()}
    torch.manual_seed(s["seed"])
    model = Field(s["L"])
    poses = torch.zeros(len(cams), 6, requires_grad=True)   # axis-angle and shift per camera
    groups = [{"params": model.parameters(), "lr": 1e-3}]
    if s["refine"]:
        groups.append({"params": [poses], "lr": 2e-3})
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.1 ** (k / s["steps"]))
    grid = Grid() if s["grid"] else None
    gen = torch.Generator().manual_seed(s["seed"])
    ckpt = cache_dir() / f"{_stem(s)}.ckpt"
    state = {"step": 0, "seconds": 0.0, "history": [], "losses": []}
    if ckpt.exists():
        saved = torch.load(ckpt, weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        gen.set_state(saved["gen"])
        poses.data = saved["poses"]
        if grid is not None:
            grid.occupied = saved["grid"]
        state = saved["state"]
    for step in range(state["step"] + 1, s["steps"] + 1):
        begin = time.perf_counter()
        if s["refine"]:
            model.alpha = torch.tensor(min(1.0, step / (0.4 * s["steps"])) * s["L"])
        i = torch.randint(0, len(o), (s["batch"],), generator=gen)
        oi, di = o[i], d[i]
        if s["refine"]:
            turn = rotation(poses[index[i], :3])
            di = (turn @ di[..., None])[..., 0]
            oi = oi + poses[index[i], 3:]
        rgb, w, _ = march(model, oi, di, gen=gen, grid=grid)
        loss = ((rgb - target[i]) ** 2).mean()
        total = loss + s["reg"] * w.sum(1).mean() if s["reg"] else loss
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        if grid is not None and step >= 500 and step % 250 == 0:
            grid.update(model, gen)
        state["seconds"] += time.perf_counter() - begin
        state["losses"].append(loss.item())
        if step % 500 == 0:
            model.alpha = None
            scores = _evaluate(model.eval(), held, truth, grid)
            model.train()
            fraction = float(grid.occupied.float().mean()) if grid is not None else 1.0
            state["history"].append([step, 10 * np.log10(1 / np.mean(state["losses"][-500:])),
                                     scores["above"], scores["ring"], state["seconds"], fraction])
            state["step"] = step
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "gen": gen.get_state(), "poses": poses.data, "state": state,
                         "grid": grid.occupied if grid is not None else None}, ckpt)
    pose_error = [angle_between(a, Camera(b.K, b.R @ rotation(p[None, :3])[0].double().numpy().T, b.t, b.size))
                  for a, b, p in zip(cams, believed, poses.detach(), strict=True)] if s["refine"] else []
    report = {"settings": s, "history": state["history"], "seconds": state["seconds"],
              "pose_error": pose_error, "grid": grid.occupied.tolist() if grid is not None else None}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(s)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(s)}.json")


def trained(**changes):
    """The cached run with DEFAULTS changed by `changes`; trains it first if it is not cached."""
    settings = {**DEFAULTS, **changes}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = Field(settings["L"])
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds, model.settings = report["history"], report["seconds"], settings
    model.pose_error = report["pose_error"]
    model.grid = None
    if report["grid"] is not None:
        model.grid = Grid()
        model.grid.occupied = torch.tensor(report["grid"])
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
