"""A pinhole camera and a small ray caster: Book 14, chapter 1, used in chapters 7 to 11.

Camera frame: x right, y down, z forward. A world point X is seen at X_c = R X + t.
Pixel (u, v): u to the right, v down, origin at the image's top-left corner, so pixel
centres sit at half-integers. The world is z-up, in metres. Distortion is radial, on
normalised coordinates: x_d = x (1 + k1 r^2 + k2 r^4).
"""
from dataclasses import dataclass, field

import numpy as np


def intrinsics(f, size):
    """K for focal length f in pixels and an image (width, height), centred."""
    w, h = size
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """(R, t) of a camera at eye looking at target, the world's up at the top of the image."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    return R, -R @ eye


def distort(xy, k):
    """Radial distortion of normalised coordinates xy (..., 2) by k = (k1, k2)."""
    r2 = (xy**2).sum(-1, keepdims=True)
    return xy * (1 + k[0] * r2 + k[1] * r2**2)


def undistort(xy, k, iterations=10):
    """Invert distort, by Newton's method on the radius: distorted xy (..., 2) -> xy."""
    rd = np.linalg.norm(xy, axis=-1, keepdims=True)
    r = rd.copy()
    for _ in range(iterations):
        g = r * (1 + k[0] * r**2 + k[1] * r**4) - rd
        r = r - g / (1 + 3 * k[0] * r**2 + 5 * k[1] * r**4)
    return xy * np.divide(r, rd, out=np.ones_like(rd), where=rd > 0)


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    size: tuple
    dist: tuple = field(default=(0.0, 0.0))

    def project(self, points):
        """World points (n, 3) -> pixels (n, 2), depths (n,), and seen (in front, inside)."""
        cam = np.asarray(points, float) @ self.R.T + self.t
        depth = cam[:, 2]
        xy = distort(cam[:, :2] / depth[:, None], self.dist)
        uv = xy @ self.K[:2, :2].T + self.K[:2, 2]
        w, h = self.size
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        return uv, depth, (depth > 0) & inside

    def rays(self, supersample=1):
        """Rays through pixel centres (s x s per pixel): world origins, unit directions."""
        w, h = self.size
        s = supersample
        u, v = np.meshgrid((np.arange(w * s) + 0.5) / s, (np.arange(h * s) + 0.5) / s)
        xy = (np.stack([u.ravel(), v.ravel()], -1) - self.K[:2, 2]) / np.diag(self.K)[:2]
        xy = undistort(xy, self.dist) if any(self.dist) else xy
        d = np.concatenate([xy, np.ones((len(xy), 1))], 1) @ self.R
        origin = -self.R.T @ self.t
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.broadcast_to(origin, d.shape).copy(), d


def ring(n, radius, height, target, f, size, start=0.0):
    """n cameras evenly spaced on a horizontal circle around target, all looking at it."""
    target = np.asarray(target, float)
    cams = []
    for i in range(n):
        a = start + 2 * np.pi * i / n
        eye = target + np.array([radius * np.cos(a), radius * np.sin(a), height])
        cams.append(Camera(intrinsics(f, size), *look_at(eye, target), size))
    return cams


# The scene: spheres, axis-aligned boxes and a checkered floor at z = 0, under one light.
LIGHT = np.array([0.4, -0.5, 0.77]) / np.linalg.norm([0.4, -0.5, 0.77])
SKY = np.array([0.75, 0.82, 0.92])


@dataclass
class Scene:
    spheres: list = field(default_factory=list)   # (centre, radius, colour, shine)
    boxes: list = field(default_factory=list)     # (low corner, high corner, colour)
    floor: bool = True


def _hit_sphere(o, d, centre, radius):
    oc = o - centre
    b = (oc * d).sum(1)
    disc = b**2 - ((oc**2).sum(1) - radius**2)
    t = -b - np.sqrt(np.maximum(disc, 0))
    return np.where((disc >= 0) & (t > 1e-6), t, np.inf)


def _hit_box(o, d, low, high):
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (low - o) / d, (high - o) / d
    near = np.nanmax(np.minimum(t1, t2), 1)
    far = np.nanmin(np.maximum(t1, t2), 1)
    return np.where((far >= near) & (near > 1e-6), near, np.inf)


def _box_normal(p, low, high):
    centre, half = (low + high) / 2, (high - low) / 2
    q = (p - centre) / half
    axis = np.abs(q).argmax(1)
    n = np.zeros_like(p)
    n[np.arange(len(p)), axis] = np.sign(q[np.arange(len(p)), axis])
    return n


def cast(scene, origins, dirs):
    """Colours (n, 3) in [0, 1] and distances along each ray (n,), inf where it sees sky."""
    n = len(dirs)
    best, colour = np.full(n, np.inf), np.tile(SKY, (n, 1))
    normal, shine = np.zeros((n, 3)), np.zeros(n)
    for centre, radius, rgb, gloss in scene.spheres:
        t = _hit_sphere(origins, dirs, np.asarray(centre, float), radius)
        m = t < best
        best[m], colour[m], shine[m] = t[m], rgb, gloss
        normal[m] = (origins[m] + t[m, None] * dirs[m] - centre) / radius
    for low, high, rgb in scene.boxes:
        low, high = np.asarray(low, float), np.asarray(high, float)
        t = _hit_box(origins, dirs, low, high)
        m = t < best
        best[m], colour[m], shine[m] = t[m], rgb, 0.0
        normal[m] = _box_normal(origins[m] + t[m, None] * dirs[m], low, high)
    if scene.floor:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dirs[:, 2] < 0, -origins[:, 2] / dirs[:, 2], np.inf)
        m = (t > 1e-6) & (t < best)
        p = origins[m] + t[m, None] * dirs[m]
        check = (np.floor(p[:, 0] * 2) + np.floor(p[:, 1] * 2)) % 2
        best[m], shine[m] = t[m], 0.0
        colour[m] = np.where(check[:, None] > 0, [0.55, 0.55, 0.5], [0.85, 0.85, 0.8])
        normal[m] = [0.0, 0.0, 1.0]
    hit = np.isfinite(best)
    lambert = np.clip((normal * LIGHT).sum(1), 0, 1)
    halfway = LIGHT - dirs
    halfway /= np.linalg.norm(halfway, axis=1, keepdims=True)
    spec = shine * np.clip((normal * halfway).sum(1), 0, 1) ** 40
    lit = colour * (0.3 + 0.7 * lambert[:, None]) + spec[:, None]
    return np.where(hit[:, None], np.clip(lit, 0, 1), colour), best


def render(scene, camera, supersample=1):
    """An image (3, H, W) float32 in [0, 1], depths (H, W) along the optical axis (sky: inf).

    With supersample s, s x s rays per pixel are averaged (a box filter); depth: centre ray.
    """
    w, h = camera.size
    s = supersample
    o, d = camera.rays(s)
    rgb, dist = cast(scene, o, d)
    image = rgb.reshape(h, s, w, s, 3).mean((1, 3)).transpose(2, 0, 1).astype(np.float32)
    o1, d1 = camera.rays(1)
    _, dist1 = cast(scene, o1, d1)
    depth = dist1 * (d1 @ camera.R[2])
    return image, depth.reshape(h, w)
