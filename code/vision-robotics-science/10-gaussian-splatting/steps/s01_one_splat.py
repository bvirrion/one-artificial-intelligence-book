"""One 2D Gaussian splat on a 32 x 32 canvas, and the pixels it reaches."""
import numpy as np

W = H = 32
mean = np.array([12.3, 16.7])                    # pixels
cov = np.array([[9.0, 4.0], [4.0, 4.0]])          # pixels squared
opacity = 0.8

v, u = np.mgrid[0:H, 0:W] + 0.5                   # pixel centres
d = np.stack([u - mean[0], v - mean[1]], -1)      # (H, W, 2)
power = -0.5 * np.einsum("hwi,ij,hwj->hw", d, np.linalg.inv(cov), d)
alpha = opacity * np.exp(power)                   # how much of the splat each pixel takes

seen = alpha >= 1 / 255                           # below this, an 8-bit image cannot tell
lam = np.linalg.eigvalsh(cov)
k = np.sqrt(2 * np.log(255 * opacity))            # the footprint is the ellipse at k sigma
row, col = np.unravel_index(alpha.argmax(), alpha.shape)
print(f"peak alpha {alpha.max():.3f} at row {row}, column {col}")
print(f"axes of the covariance: sigma {np.sqrt(lam[1]):.2f} and {np.sqrt(lam[0]):.2f} px")
print(f"footprint: {seen.sum()} pixels; the ellipse at {k:.2f} sigma has area "
      f"{np.pi * k * k * np.sqrt(lam.prod()):.1f}")
for row in range(10, 23):
    print("".join("#" if a > 0.4 else "+" if a > 0.05 else "." if s else " "
                  for a, s in zip(alpha[row, 2:24], seen[row, 2:24], strict=True)).rstrip())
