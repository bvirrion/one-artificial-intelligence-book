"""Exercise 8: the gauge of bundle adjustment. The Jacobian of s11's residuals at the
solution of one scene: its smallest singular values, with the first camera fixed; and the
cost after the whole solution is scaled by 2, which changes no pixel."""
import _load  # noqa: F401
import numpy as np
from geometry import K, chain, views
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

STEPS, N, V = (0.0, 0.5, 1.0, 1.5, 2.0), 50, 5


def residuals(p, uvs):
    X, out = p[6 * (V - 1):].reshape(N, 3), []
    poses = [np.zeros(6)] + list(p[:6 * (V - 1)].reshape(V - 1, 6))
    for r, uv in zip(poses, uvs, strict=True):
        x = (X @ Rotation.from_rotvec(r[:3]).as_matrix().T + r[3:]) @ K.T
        out.append(x[:, :2] / x[:, 2:] - uv)
    return np.concatenate(out).ravel()


_, cams, uvs = views(steps=STEPS, seed=0)
est, X = chain(uvs, first_step=0.5)
p0 = np.concatenate([np.r_[Rotation.from_matrix(R).as_rotvec(), t] for R, t in est[1:]]
                    + [X.ravel()])
fit = least_squares(residuals, p0, args=(uvs,))
s = np.linalg.svd(fit.jac, compute_uv=False)
print(f"{fit.jac.shape[1]} parameters; the three smallest singular values of the Jacobian,"
      f" over the largest: {' '.join(f'{x:.1e}' for x in s[-3:] / s[0])}")
scaled = fit.x.copy()
scaled[:6 * (V - 1)].reshape(V - 1, 6)[:, 3:] *= 2               # every translation
scaled[6 * (V - 1):] *= 2                                         # every point
print(f"cost {fit.cost:.4f}; with every point and translation doubled"
      f" {0.5 * (residuals(scaled, uvs) ** 2).sum():.4f}")
