"""Ch. 8's generated rooms: a floor, three walls and a few spheres and boxes, seen by a camera
1.2 m above the floor. Every length, the camera's height and the floor's squares included,
scales with `scale`, so a room at scale 2 gives exactly the image of the room at scale 1.
The lab camera's floor has fixed 0.5 m squares, so the rooms draw their own floor: squares of
`room.square` metres, alternating or, with speckle, of random greys."""
import numpy as np
from lab.camera import LIGHT, Camera, Scene, cast, intrinsics, look_at

WALL = (0.80, 0.78, 0.72)


def room(seed, scale=1.0, speckle=False):
    """With speckle, the floor is 5 cm squares of random greys, which stereo can match."""
    rng = np.random.default_rng(seed)
    s = scale
    boxes = [((-4 * s, 9 * s, 0), (4 * s, 9.2 * s, 6 * s), WALL),       # back wall
             ((-4.2 * s, 0, 0), (-4 * s, 9.2 * s, 6 * s), WALL),        # left wall
             ((4 * s, 0, 0), (4.2 * s, 9.2 * s, 6 * s), WALL)]          # right wall
    spheres = []
    for _ in range(rng.integers(3, 6)):
        x, y, r = rng.uniform(-3, 3), rng.uniform(2.5, 8), rng.uniform(0.25, 0.8)
        colour = tuple(rng.uniform(0.15, 0.95, 3))
        if rng.random() < 0.5:
            spheres.append(((x * s, y * s, r * s), r * s, colour, 0.3))
        else:
            h = rng.uniform(0.3, 1.5)
            low, high = (s * (x - r), s * (y - r), 0), (s * (x + r), s * (y + r), s * h)
            boxes.append((low, high, colour))
    scene = Scene(spheres=spheres, boxes=boxes, floor=False)
    scene.square, scene.speckle = (0.05 if speckle else 0.5) * s, speckle
    return scene


def cast_room(scene, origins, dirs):
    """The lab camera's cast, with the room's floor at z = 0 (matte, lit like the lab's)."""
    rgb, best = cast(scene, origins, dirs)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dirs[:, 2] < 0, -origins[:, 2] / dirs[:, 2], np.inf)
    m = (t > 1e-6) & (t < best)
    p = origins[m] + t[m, None] * dirs[m]
    i, j = np.floor(p[:, 0] / scene.square), np.floor(p[:, 1] / scene.square)
    colour = np.where(((i + j) % 2)[:, None] > 0, [0.55, 0.55, 0.5], [0.85, 0.85, 0.8])
    if scene.speckle:                               # a fixed pseudo-random grey per square
        g = (np.sin(i * 12.9898 + j * 78.233) * 43758.5453) % 1.0
        colour = (0.3 + 0.6 * g)[:, None] * np.ones(3)
    rgb[m] = np.clip(colour * (0.3 + 0.7 * np.clip(LIGHT[2], 0, 1)), 0, 1)
    best[m] = t[m]
    return rgb, best


def render(scene, camera, supersample=1):
    """As lab.camera.render, with the room's floor."""
    w, h = camera.size
    s = supersample
    rgb, _ = cast_room(scene, *camera.rays(s))
    image = rgb.reshape(h, s, w, s, 3).mean((1, 3)).transpose(2, 0, 1).astype(np.float32)
    o1, d1 = camera.rays(1)
    _, dist1 = cast_room(scene, o1, d1)
    return image, (dist1 * (d1 @ camera.R[2])).reshape(h, w)


def camera(size=(32, 32), f=28.0, scale=1.0, dx=0.0):
    """Looking along +y and slightly down, from 1.2 m; dx moves it sideways, not turned."""
    eye = np.array([dx, 0.0, 1.2]) * scale
    R, t = look_at(eye, eye + np.array([0.0, 6.0, -0.9]) * scale)
    return Camera(intrinsics(f, size), R, t, size)


def rooms(n, seed, scale=1.0, size=(32, 32), f=28.0):
    """n rendered rooms: images (n, 3, H, W) and depths (n, H, W) in metres, float32."""
    ims, deps = [], []
    for k in range(n):
        im, d = render(room(seed * 100_000 + k, scale), camera(size, f, scale), supersample=2)
        ims.append(im)
        deps.append(d.astype(np.float32))
    return np.stack(ims), np.stack(deps)
