import numpy as np
from scipy.spatial.transform import Rotation

rng = np.random.default_rng(0)
K_TRUE = np.array([[500.0, 0.0, 330.0], [0.0, 505.0, 235.0], [0.0, 0.0, 1.0]])  # 640 x 480
SQUARE = 0.03  # metres between neighbouring corners of the board
BOARD = np.array([[i, j, 0.0] for j in range(6) for i in range(8)]) * SQUARE
BOARD -= BOARD.mean(0)  # the board's own frame: its plane is z = 0, its centre the origin
NOISE = 0.3  # pixels: the standard deviation of the corner detector's error


def project(K, rvec, t, points):
    """Pixels of points under a pose (rotation vector, translation) and intrinsics K."""
    cam = Rotation.from_rotvec(rvec).apply(points) + t
    return cam[:, :2] / cam[:, 2:3] @ K[:2, :2].T + K[:2, 2]


def make_views(n, tilt=0.6):
    """n photographs of the board, tilted by up to `tilt` radians, with noisy corners."""
    views = []
    for _ in range(n):
        rvec = rng.uniform(-tilt, tilt, 3) * [1.0, 1.0, 0.5]
        t = np.array([*rng.uniform(-0.05, 0.05, 2), rng.uniform(0.45, 0.65)])
        noise = rng.normal(0.0, NOISE, (len(BOARD), 2))
        views.append(project(K_TRUE, rvec, t, BOARD) + noise)
    return views


def homography(xy, uv):
    """The 3 x 3 matrix H with uv ~ H (x, y, 1): direct linear transform, normalised."""
    def normaliser(p):
        c = p.mean(0)
        s = np.sqrt(2) / np.linalg.norm(p - c, axis=1).mean()
        return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    T, U = normaliser(xy), normaliser(uv)
    a = np.hstack([xy, np.ones((len(xy), 1))]) @ T.T
    b = np.hstack([uv, np.ones((len(uv), 1))]) @ U.T
    rows = []
    for (x, y, w), (u, v, _) in zip(a, b, strict=True):
        rows.append([x, y, w, 0, 0, 0, -u * x, -u * y, -u * w])
        rows.append([0, 0, 0, x, y, w, -v * x, -v * y, -v * w])
    H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)  # the null direction
    return np.linalg.inv(U) @ H @ T


def constraint(H, i, j):
    """The row v_ij with h_i^T B h_j = v_ij . b, b = (B11, B12, B22, B13, B23, B33)."""
    a, c = H[:, i], H[:, j]
    return np.array([a[0] * c[0], a[0] * c[1] + a[1] * c[0], a[1] * c[1],
                     a[2] * c[0] + a[0] * c[2], a[2] * c[1] + a[1] * c[2], a[2] * c[2]])


def closed_form(Hs):
    """Zhang's closed form: two equations per view on B = K^-T K^-1, then K from B."""
    V = np.vstack([[constraint(H, 0, 1), constraint(H, 0, 0) - constraint(H, 1, 1)]
                   for H in Hs])
    B11, B12, B22, B13, B23, B33 = np.linalg.svd(V)[2][-1]
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12**2)
    lam = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11
    alpha, beta = np.sqrt(lam / B11), np.sqrt(lam * B11 / (B11 * B22 - B12**2))
    gamma = -B12 * alpha**2 * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha**2 / lam
    return np.array([[alpha, gamma, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]])


def pose(K, H):
    """The board's rotation vector and translation in one view, from K and that view's H."""
    A = np.linalg.inv(K) @ H
    s = np.sign(A[2, 2]) / np.linalg.norm(A[:, 0])  # the board is in front: t_z > 0
    r1, r2, t = s * A[:, 0], s * A[:, 1], s * A[:, 2]
    U, _, Vt = np.linalg.svd(np.stack([r1, r2, np.cross(r1, r2)], 1))
    return Rotation.from_matrix(U @ Vt).as_rotvec(), t


def residuals(params, views):
    """Each corner's predicted pixel minus its measured one; params: fx, fy, cx, cy, poses."""
    K = np.array([[params[0], 0.0, params[2]], [0.0, params[1], params[3]], [0.0, 0.0, 1.0]])
    poses = params[4:].reshape(-1, 2, 3)  # a rotation vector and a translation per view
    return np.concatenate([project(K, r, t, BOARD) - uv
                           for (r, t), uv in zip(poses, views, strict=True)]).ravel()


def rms(params, views):
    """Root mean square distance, in pixels, between predicted and measured corners."""
    return np.sqrt((residuals(params, views).reshape(-1, 2) ** 2).sum(1).mean())


def jacobian(params, views, r, h=1e-6):
    steps_h = np.eye(len(params)) * h
    return np.stack([(residuals(params + e, views) - r) / h for e in steps_h], 1)


def gauss_newton(params, views, steps=8):
    for i in range(steps):
        r = residuals(params, views)
        J = jacobian(params, views, r)
        params = params + np.linalg.solve(J.T @ J, -J.T @ r)
        print(f"  Gauss-Newton {i + 1}: fx {params[0]:7.1f},"
              f" error {rms(params, views):9.3f}")
    return params


def levenberg_marquardt(params, views, steps=12, damping=1e-3):
    """Gauss-Newton with a damped step, accepted only if it lowers the squared error."""
    cost = (residuals(params, views) ** 2).sum()
    for i in range(steps):
        r = residuals(params, views)
        J = jacobian(params, views, r)
        A = J.T @ J
        for _ in range(20):  # raise the damping until a step goes downhill
            new = params + np.linalg.solve(A + damping * np.diag(np.diag(A)), -J.T @ r)
            new_cost = (residuals(new, views) ** 2).sum()
            if new_cost < cost:
                params, cost, damping = new, new_cost, damping / 10
                break
            damping *= 10
        print(f"  damped {i + 1:2d}:    fx {params[0]:7.1f}, error {rms(params, views):9.3f}")
    return params


views = make_views(8)
Hs = [homography(BOARD[:, :2], uv) for uv in views]
guess = np.array([[3000.0, 0.0, 320.0], [0.0, 3000.0, 240.0], [0.0, 0.0, 1.0]])
poses = [np.concatenate(pose(guess, H)) for H in Hs]
start = np.concatenate([[3000.0, 3000.0, 320.0, 240.0], *poses])
print(f"start: fx 3000.0, error {rms(start, views):.3f} pixels")
gauss_newton(start, views, steps=7)
final = levenberg_marquardt(start, views)
print(f"damped, final: fx {final[0]:.2f} fy {final[1]:.2f}"
      f" cx {final[2]:.2f} cy {final[3]:.2f}")
