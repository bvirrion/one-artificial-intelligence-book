"""Exercise 4: the known field rendered with 16 to 256 samples per ray: pixels on a sphere,
and the error of the expected depth against the ray caster."""
import _load  # noqa: F401
import numpy as np
from lab.camera import Scene, cast
from nerf import FAR, NEAR, SCENE, all_rays, cameras, composite, samples, two_spheres

o, d = all_rays([cameras()[0]])
_, dist = cast(Scene(spheres=SCENE.spheres, floor=False), o.double().numpy(), d.double().numpy())
hit = np.isfinite(dist)
for n in (16, 32, 64, 128, 256):
    t = samples(len(o), n)
    _, w = composite(*two_spheres(o[:, None] + t[..., None] * d[:, None]), t)
    seen = (w.sum(1) > 0.5).numpy()
    depth = ((w * t).sum(1) / w.sum(1).clamp(min=1e-9)).numpy()
    err = np.abs(depth - dist)[seen & hit]
    print(f"{n:3d} samples, {(FAR - NEAR) / n:.4f} m apart: {seen.sum()} pixels on a sphere;"
          f" depth error median {np.median(err):.4f} m, largest {err.max():.4f} m")
