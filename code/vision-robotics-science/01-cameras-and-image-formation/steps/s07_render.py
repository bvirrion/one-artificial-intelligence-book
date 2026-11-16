import numpy as np
from lab.camera import Camera, Scene, intrinsics, look_at, render

scene = Scene(boxes=[((-0.25, -0.25, 0.0), (0.25, 0.25, 0.5), (0.8, 0.25, 0.2)),   # the cube
                     ((-1.0, 3.0, 0.0), (1.0, 3.1, 1.5), (0.3, 0.45, 0.8))])       # the wall


def back_project(camera, depth):
    """Each pixel's 3D point in the world, from its depth along the optical axis."""
    origins, dirs = camera.rays()
    along = depth.ravel() / (dirs @ camera.R[2])  # distance along each ray
    return origins + along[:, None] * dirs


print("distance  cube  wall  floor   sky   round trip (pixels)")
for distance in (1.0, 2.5, 6.0):
    f = 56.0 * (distance - 0.25)
    pose = look_at((0.0, -distance, 0.25), (0.0, 0.0, 0.25))
    camera = Camera(intrinsics(f, (64, 64)), *pose, (64, 64))
    image, depth = render(scene, camera)
    seen = np.isfinite(depth.ravel())
    points = back_project(camera, np.where(np.isfinite(depth), depth, 1.0))
    wall = seen & (points[:, 1] > 2.99)
    floor = seen & ~wall & (points[:, 2] < 1e-6)
    cube = seen & ~wall & ~floor
    uv, _, _ = camera.project(points[seen])
    centres = np.stack(np.meshgrid(np.arange(64) + 0.5, np.arange(64) + 0.5), -1)
    centres = centres.reshape(-1, 2)
    error = np.abs(uv - centres[seen]).max()
    shares = " ".join(f"{m.mean():5.1%}" for m in (cube, wall, floor, ~seen))
    print(f"{distance:6.1f} m {shares}   {error:.1e}")
