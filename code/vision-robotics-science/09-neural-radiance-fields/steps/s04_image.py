"""A whole 32 x 32 image of the known field, rendered by compositing, against the lab's ray
caster: which pixels see a sphere, and the depth where both do."""
import numpy as np
from lab.camera import Scene, cast
from nerf import FAR, NEAR, SCENE, all_rays, cameras, composite, samples, two_spheres

spheres_only = Scene(spheres=SCENE.spheres, floor=False)
cam = cameras()[0]
o, d = all_rays([cam])
t = samples(len(o), 128)
sigma, rgb = two_spheres(o[:, None] + t[..., None] * d[:, None])
colour, w = composite(sigma, rgb, t)
seen = (w.sum(1) > 0.5).numpy()
depth = ((w * t).sum(1) / w.sum(1).clamp(min=1e-9)).numpy()
_, dist = cast(spheres_only, o.double().numpy(), d.double().numpy())
hit = np.isfinite(dist)
both = seen & hit
err = np.abs(depth[both] - dist[both])
print(f"pixels on a sphere: compositing {seen.sum()}, ray caster {hit.sum()},"
      f" both {both.sum()}")
print(f"depth on the spheres: error median {np.median(err):.3f} m,"
      f" largest {err.max():.3f} m; samples {(FAR - NEAR) / 128:.3f} m apart")
print(f"image {tuple(colour.T.reshape(3, 32, 32).shape)},"
      f" colours from {colour.min():.2f} to {colour.max():.2f}")
