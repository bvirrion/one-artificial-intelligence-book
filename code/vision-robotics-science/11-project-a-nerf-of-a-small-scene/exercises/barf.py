"""Exercise 7: the one-degree run again, with a learnt correction per camera and BARF's
coarse-to-fine bands. The angle left between each corrected pose and the true one; the
similarity (scale, rotation, shift) that maps the true camera centres onto the learnt ones;
and the held-out PSNR with the true held-out poses, then with those poses moved into the
learnt frame by that similarity."""
import _load  # noqa: F401
import numpy as np
import torch
from acceptance import check
from roomnerf import DEFAULTS, _stem, all_rays, cache_dir, cameras, held_out, march, psnr, trained, views

RUN = {"high": 20, "grid": True, "steps": 15000, "noise": 1.0}
for name, change in (("believed poses", {}), ("refined, coarse to fine", {"refine": True})):
    model = trained(**RUN, **change)
    above, passed = check(model, model.seconds)
    print(f"{name}: last batch {model.history[-1][1]:.1f} dB, above {above:.1f} dB, "
          f"{model.seconds / 60:.1f} min: {'PASS' if passed else 'FAIL'}")

e = np.array(model.pose_error)
print(f"rotation error left: median {np.median(e):.2f} deg, largest {e.max():.2f} deg (1.00 before)")
shift = torch.load(cache_dir() / f"{_stem({**DEFAULTS, **RUN, 'refine': True})}.ckpt",
                   weights_only=False)["poses"][:, 3:].double().numpy()
true = np.array([-c.R.T @ c.t for c in cameras(40, 20)])
learnt = true + shift

# Umeyama's least-squares similarity: learnt ~ s R true + t.
a, b = true - true.mean(0), learnt - learnt.mean(0)
U, S, Vt = np.linalg.svd(b.T @ a / len(a))
D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
R = U @ D @ Vt
s = np.trace(np.diag(S) @ D) / a.var(0).sum()
t = learnt.mean(0) - s * R @ true.mean(0)
left = np.linalg.norm(learnt - (s * true @ R.T + t), axis=1)
angle = np.degrees(np.arccos((np.trace(R) - 1) / 2))
print(f"learnt frame: scale {s:.3f}, turned {angle:.2f} deg, shifted {np.linalg.norm(t) * 100:.0f} cm; "
      f"centres left {np.median(left) * 100:.1f} cm apart")


def render(cam, move):
    o, d, _ = all_rays([cam])
    if move:
        o = torch.tensor(s * o.double().numpy() @ R.T + t, dtype=torch.float32)
        d = torch.tensor(d.double().numpy() @ R.T, dtype=torch.float32)
    with torch.no_grad():
        rgb = torch.cat([march(model, x, y, grid=model.grid, stratified=False)[0]
                         for x, y in zip(o.split(1024), d.split(1024), strict=True)])
    return rgb.T.reshape(3, *cam.size[::-1]).numpy()


for group, cams in held_out().items():
    truth = views(cams)
    score = [np.mean([psnr(render(c, move), v) for c, v in zip(cams, truth, strict=True)])
             for move in (False, True)]
    print(f"held-out {group}: {score[0]:.1f} dB at the true poses, {score[1]:.1f} dB moved into "
          f"the learnt frame")
