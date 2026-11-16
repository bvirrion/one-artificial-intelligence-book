"""Bundle adjustment: start from the chained poses and the first pair's points, then move
every pose but the first and every point to minimise the reprojection error in all five
views, with scipy's least_squares told which parameters each residual depends on. Rescaled
afterwards so the first step is 0.5 m, as the chain assumed. Median over the same 20
scenes."""
import numpy as np
from geometry import K, angle, chain, in_first_frame, views
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

STEPS, N = (0.0, 0.5, 1.0, 1.5, 2.0), 50
V = len(STEPS)


def unpack(p):
    poses = [(np.eye(3), np.zeros(3))]
    for r in p[:6 * (V - 1)].reshape(V - 1, 6):
        poses.append((Rotation.from_rotvec(r[:3]).as_matrix(), r[3:]))
    return poses, p[6 * (V - 1):].reshape(N, 3)


def residuals(p, uvs):
    poses, X = unpack(p)
    out = []
    for (R, t), uv in zip(poses, uvs, strict=True):
        x = (X @ R.T + t) @ K.T
        out.append(x[:, :2] / x[:, 2:] - uv)
    return np.concatenate(out).ravel()


def sparsity():
    S = lil_matrix((2 * N * V, 6 * (V - 1) + 3 * N), dtype=int)
    for i in range(V):
        for j in range(N):
            rows = 2 * (i * N + j) + np.arange(2)
            if i > 0:
                S[rows[:, None], 6 * (i - 1) + np.arange(6)] = 1
            S[rows[:, None], 6 * (V - 1) + 3 * j + np.arange(3)] = 1
    return S


S, rms, off, turn = sparsity(), [], [], []
for seed in range(20):
    _, cams, uvs = views(steps=STEPS, seed=seed)
    est, X = chain(uvs, first_step=0.5)
    p0 = np.concatenate([np.r_[Rotation.from_matrix(R).as_rotvec(), t] for R, t in est[1:]]
                        + [X.ravel()])
    fit = least_squares(residuals, p0, jac_sparsity=S, x_scale="jac", args=(uvs,))
    poses, _ = unpack(fit.x)
    s = 0.5 / np.linalg.norm(poses[1][0].T @ poses[1][1])     # the first step back to 0.5 m
    true = in_first_frame(cams)
    rms.append([np.sqrt(np.mean(residuals(q, uvs) ** 2)) for q in (p0, fit.x)])
    off.append([np.linalg.norm((R.T @ t) * s - R_.T @ t_)
                for (R, t), (R_, t_) in zip(poses, true, strict=True)])
    turn.append([angle(R, R_) for (R, _), (R_, _) in zip(poses, true, strict=True)])
print(f"{S.shape[1]} parameters, {S.shape[0]} residuals;"
      f" the Jacobian has {S.nnz} nonzero entries,"
      f" {S.nnz / np.prod(S.shape):.1%} of them")
print(f"reprojection error, root mean square: {np.median(rms, 0)[0]:.2f} pixels chained,"
      f" {np.median(rms, 0)[1]:.2f} after")
for i in range(V):
    print(f"view {i + 1}: position off by {np.median(np.array(off)[:, i]) * 1000:4.0f} mm,"
          f" rotation off by {np.median(np.array(turn)[:, i]):.2f} degrees")
