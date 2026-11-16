"""Ch. 7's two-view geometry: a scene of points seen by two cameras, the eight-point
algorithm, the four poses of an essential matrix, triangulation and RANSAC. Chapter-local,
not lab.

    views(n=50, steps=(0, 0.5), noise=0.5, seed=0) -> points, cameras, pixels of each view
    two_views(n=50, step=0.5, noise=0.5, seed=0) -> View(points, cams, uv1, uv2)
    design(x1, x2) -> the eight-point equations, one row per match
    skew(t); essential(R, t); relative(cam1, cam2) -> (R, t) with X2 = R X1 + t
    eight_point(x1, x2, normalise=True) -> 3 x 3 matrix F with x2^T F x1 = 0, unit norm
    epipolar_error(F, uv1, uv2) -> distance of each uv2 to its epipolar line, pixels
    poses(E) -> four (R, t); triangulate(P1, P2, uv1, uv2) -> (n, 3)
"""
from dataclasses import dataclass

import numpy as np
from lab.camera import Camera, intrinsics, look_at

K = intrinsics(500.0, (640, 480))


@dataclass
class View:
    points: np.ndarray
    cams: list
    uv1: np.ndarray
    uv2: np.ndarray


def views(n=50, steps=(0.0, 0.5), noise=0.5, seed=0, scale=1.0, plane=False):
    """Points 4 to 8 m ahead of a camera at 1.5 m height looking along +y; one camera at each
    of `steps` metres to the right, each turned to look at the same point 6 m ahead. With
    plane=True every point lies on the wall y = 6. Returns points, cameras, pixels."""
    rng = np.random.default_rng(seed)
    pts = np.c_[rng.uniform(-2, 2, n), rng.uniform(4, 8, n), rng.uniform(0.2, 2.8, n)]
    if plane:
        pts[:, 1] = 6.0
    cams = []
    for dx in steps:
        R, t = look_at(np.array([dx, 0.0, 1.5]) * scale, np.array([0.0, 6.0, 1.5]) * scale)
        cams.append(Camera(K, R, t, (640, 480)))
    pts = pts * scale
    return pts, cams, [c.project(pts)[0] + rng.normal(0, noise, (n, 2)) for c in cams]


def two_views(n=50, step=0.5, noise=0.5, seed=0, scale=1.0, plane=False):
    pts, cams, uv = views(n, (0.0, step), noise, seed, scale, plane)
    return View(pts, cams, uv[0], uv[1])


def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def relative(c1, c2):
    R = c2.R @ c1.R.T
    return R, c2.t - R @ c1.t


def essential(R, t):
    return skew(t) @ R


def homogeneous(uv):
    return np.c_[uv, np.ones(len(uv))]


def normaliser(uv):
    """Hartley's: move the centroid to the origin and scale the mean distance to sqrt(2)."""
    c = uv.mean(0)
    s = np.sqrt(2) / np.linalg.norm(uv - c, axis=1).mean()
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def design(x1, x2):
    """One row per match, kron(x2, x1): row . vec(F) = x2^T F x1."""
    a, b = homogeneous(x1), homogeneous(x2)
    return np.einsum("ni,nj->nij", b, a).reshape(len(a), 9)


def eight_point(x1, x2, normalise=True):
    T1, T2 = (normaliser(x1), normaliser(x2)) if normalise else (np.eye(3), np.eye(3))
    A = design((homogeneous(x1) @ T1.T)[:, :2], (homogeneous(x2) @ T2.T)[:, :2])
    F = np.linalg.svd(A)[2][-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(F)
    F = U @ np.diag([S[0], S[1], 0]) @ Vt                      # rank 2
    F = T2.T @ F @ T1
    return F / np.linalg.norm(F)


def epipolar_error(F, uv1, uv2):
    lines = homogeneous(uv1) @ F.T                             # l = F x1 for each point
    return np.abs((lines * homogeneous(uv2)).sum(1)) / np.linalg.norm(lines[:, :2], axis=1)


def poses(E):
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    return [(U @ W @ Vt, U[:, 2]), (U @ W @ Vt, -U[:, 2]),
            (U @ W.T @ Vt, U[:, 2]), (U @ W.T @ Vt, -U[:, 2])]


def triangulate(P1, P2, uv1, uv2):
    """Linear (DLT) triangulation: the null vector of four equations per point."""
    out = []
    for (u1, v1), (u2, v2) in zip(uv1, uv2, strict=True):
        A = np.array([u1 * P1[2] - P1[0], v1 * P1[2] - P1[1],
                      u2 * P2[2] - P2[0], v2 * P2[2] - P2[1]])
        X = np.linalg.svd(A)[2][-1]
        out.append(X[:3] / X[3])
    return np.array(out)


def projection(cam):
    return cam.K @ np.c_[cam.R, cam.t]


def centre(cam):
    """Where the camera is, in the world: X with R X + t = 0."""
    return -cam.R.T @ cam.t


def normalised(uv):
    """Pixels to normalised image coordinates, K^-1 (u, v, 1), first two entries."""
    return (homogeneous(uv) @ np.linalg.inv(K).T)[:, :2]


def two_view_pose(n1, n2):
    """E by the eight-point algorithm, then the one of its four poses that puts the most
    points in front of both cameras; returns R, t (|t| = 1) and the points in camera 1's
    frame."""
    E, P1 = eight_point(n1, n2), np.c_[np.eye(3), np.zeros(3)]
    best = None
    for R, t in poses(E):
        X = triangulate(P1, np.c_[R, t], n1, n2)
        front = ((X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)).sum()
        if best is None or front > best[0]:
            best = (front, R, t, X)
    return best[1:]


def angle(R1, R2):
    """The angle of the rotation R1^T R2, in degrees."""
    return np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))


def chain(uvs, first_step):
    """Camera poses (R, t) in camera 1's frame, X_i = R X_1 + t, from neighbouring pairs: the
    first step's length is given; each later step is scaled so that the points it shares with
    the previous pair keep their depths. Returns the poses and the first pair's points."""
    n = [normalised(uv) for uv in uvs]
    R_w, t_w, previous = np.eye(3), np.zeros(3), None
    out = [(R_w, t_w)]
    for i in range(len(n) - 1):
        R, t, X = two_view_pose(n[i], n[i + 1])         # X in camera i's frame, |t| = 1
        if previous is None:
            s, first = first_step, X * first_step
        else:
            s = np.median(np.linalg.norm(previous, axis=1) / np.linalg.norm(X, axis=1))
        R_w, t_w = R @ R_w, R @ t_w + s * t
        previous = (X * s) @ R.T + s * t                       # the same points, camera i+1
        out.append((R_w, t_w))
    return out, first


def in_first_frame(cams):
    """The true poses, re-expressed in camera 1's frame as chain() returns them."""
    R0, t0 = cams[0].R, cams[0].t
    return [(c.R @ R0.T, c.t - c.R @ R0.T @ t0) for c in cams]
