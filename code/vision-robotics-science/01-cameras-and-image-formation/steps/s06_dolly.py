import numpy as np
from lab.camera import Camera, intrinsics, look_at

CUBE = np.array([[x, y, z] for x in (-0.25, 0.25) for y in (-0.25, 0.25) for z in (0.0, 0.5)])
WALL = np.array([[-1.0, 3.0, 0.25], [1.0, 3.0, 0.25]])  # a wall 2 m wide, 3 m behind the cube


def width(camera, points):
    uv, _, _ = camera.project(points)
    return np.ptp(uv[:, 0])


print("distance   f (px)  field of view  front face  back face   wall (pixels)")
for distance in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
    f = 56.0 * (distance - 0.25)  # keeps the front face, 0.5 m wide, at 28 pixels
    eye = (0.0, -distance, 0.25)
    camera = Camera(intrinsics(f, (64, 64)), *look_at(eye, (0.0, 0.0, 0.25)), (64, 64))
    fov = np.degrees(2 * np.arctan(32 / f))
    print(f"{distance:6.1f} m {f:8.0f} {fov:11.1f} deg {width(camera, CUBE[[0, 4]]):9.1f}"
          f" {width(camera, CUBE[[2, 6]]):10.1f} {width(camera, WALL):10.1f}")
