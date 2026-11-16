"""The dolly zoom: sizes against camera distance (CSV), and three renders of it (PNG)."""
from pathlib import Path

import numpy as np
from lab.camera import Camera, Scene, intrinsics, look_at, render
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
CUBE = np.array([[x, y, z] for x in (-0.25, 0.25) for y in (-0.25, 0.25) for z in (0.0, 0.5)])
WALL = np.array([[-1.0, 3.0, 0.25], [1.0, 3.0, 0.25]])
SCENE = Scene(boxes=[((-0.25, -0.25, 0.0), (0.25, 0.25, 0.5), (0.8, 0.25, 0.2)),
                     ((-1.0, 3.0, 0.0), (1.0, 3.1, 1.5), (0.3, 0.45, 0.8))])


def camera(distance, size=64):
    f = 56.0 * (distance - 0.25) * size / 64
    return Camera(intrinsics(f, (size, size)), *look_at((0.0, -distance, 0.25), (0.0, 0.0, 0.25)),
                  (size, size))


def width(cam, points):
    return np.ptp(cam.project(points)[0][:, 0])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "dolly.csv", "w", encoding="utf8") as f:
        f.write("distance,focal,fov,front,back,wall\n")
        for d in np.arange(1.0, 8.01, 0.25):
            cam = camera(d)
            fov = np.degrees(2 * np.arctan(32 / cam.K[0, 0]))
            f.write(f"{d:.2f},{cam.K[0, 0]:.1f},{fov:.2f},{width(cam, CUBE[[0, 4]]):.2f},"
                    f"{width(cam, CUBE[[2, 6]]):.2f},{width(cam, WALL):.2f}\n")
    tiles = [render(SCENE, camera(d, 128), supersample=3)[0] for d in (1.0, 2.5, 6.0)]
    gap = np.ones((3, 128, 6), np.float32)
    strip = np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2]], 2)
    Image.fromarray((strip.transpose(1, 2, 0) * 255).round().astype(np.uint8)).save(OUT / "dolly.png")
