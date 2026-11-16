"""Many 2D splats composited front to back, checked against painting them one by one."""
import numpy as np

W = H = 32
rng = np.random.default_rng(0)
n = 40
mean = rng.uniform(4, 28, (n, 2))
a = rng.normal(0, 1.5, (n, 2, 2))
cov = a @ a.transpose(0, 2, 1) + 1.0 * np.eye(2)             # random, positive definite
colour, opacity = rng.uniform(0, 1, (n, 3)), rng.uniform(0.3, 0.95, n)
depth = rng.uniform(1, 5, n)
background = np.array([0.6, 0.75, 0.9])

v, u = np.mgrid[0:H, 0:W] + 0.5
pix = np.stack([u.ravel(), v.ravel()], -1)                   # (P, 2)
d = pix[:, None, :] - mean[None]                             # (P, n, 2)
power = -0.5 * np.einsum("pni,nij,pnj->pn", d, np.linalg.inv(cov), d)
alpha = np.minimum(opacity * np.exp(power), 0.99)            # (P, n)

order = np.argsort(depth)                                    # nearest first
al = alpha[:, order]
trans = np.cumprod(np.concatenate([np.ones((len(pix), 1)), 1 - al], 1), 1)
image = (trans[:, :-1] * al) @ colour[order] + trans[:, -1:] * background

paint = np.tile(background, (len(pix), 1))                   # far to near, the painter's way
for i in order[::-1]:
    paint = alpha[:, i:i + 1] * colour[i] + (1 - alpha[:, i:i + 1]) * paint
print(f"{n} splats, {len(pix)} pixels: largest difference {np.abs(image - paint).max():.1e}")
print(f"light left for the background: median {np.median(trans[:, -1]):.3f}, "
      f"lowest {trans[:, -1].min():.4f}")
touch = (alpha >= 1 / 255).sum(1)
print(f"splats reaching a pixel: median {np.median(touch):.0f}, most {touch.max()} of {n}")
