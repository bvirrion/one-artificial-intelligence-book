"""A checkered floor seen at a grazing angle: one ray per pixel against 16 per pixel (PNG)."""
from pathlib import Path

import numpy as np
from lab.camera import Camera, Scene, intrinsics, look_at, render
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
SCALE = 4

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cam = Camera(intrinsics(40.0, (64, 48)), *look_at((0.3, -1.0, 1.0), (1.0, 12.0, 0.0)), (64, 48))
    tiles = [render(Scene(), cam, supersample=s)[0] for s in (1, 4)]
    big = [np.kron(t, np.ones((1, SCALE, SCALE), np.float32)) for t in tiles]
    gap = np.ones((3, 48 * SCALE, 12), np.float32)
    strip = np.concatenate([big[0], gap, big[1]], 2)
    Image.fromarray((strip.transpose(1, 2, 0) * 255).round().astype(np.uint8)).save(OUT / "floor.png")
