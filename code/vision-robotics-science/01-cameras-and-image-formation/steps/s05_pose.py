import numpy as np
from lab.camera import Camera, intrinsics, look_at

# The world is z-up, in metres. The cube stands on the floor, centred on the origin.
CUBE = np.array([[x, y, z] for x in (-0.25, 0.25) for y in (-0.25, 0.25) for z in (0.0, 0.5)])
eye = np.array([1.5, -2.5, 1.2])
R, t = look_at(eye, target=(0.0, 0.0, 0.25))
camera = Camera(intrinsics(56.0, (64, 64)), R, t, (64, 64))
print(f"R R^T = I: {np.allclose(R @ R.T, np.eye(3))}, det R = {np.linalg.det(R):.6f}")
print("camera centre -R^T t =", (-R.T @ t).round(3))

uv, depth, visible = camera.project(CUBE)
for (x, y, z), (u, v), d in zip(CUBE, uv, depth, strict=True):
    print(f"  corner ({x:+.2f}, {y:+.2f}, {z:.2f}) -> pixel ({u:5.1f}, {v:5.1f}),"
          f" depth {d:.2f} m")

# A lamp 1 m behind the camera and 0.6 m above it: the camera cannot see it.
lamp = eye - R[2] + [0.0, 0.0, 0.6]
cam = R @ lamp + t
naive = camera.K @ cam
x, y, z = np.round(cam, 2) + 0.0  # + 0.0 turns -0.0 into 0.0
print(f"lamp in the camera's frame: ({x:+.2f}, {y:+.2f}, {z:+.2f}), above and behind")
print(f"divided anyway: pixel ({naive[0] / naive[2]:.1f}, {naive[1] / naive[2]:.1f})")
uv, depth, visible = camera.project(lamp[None])
print(f"lab: pixel ({uv[0, 0]:.1f}, {uv[0, 1]:.1f}), depth {depth[0]:.2f},"
      f" visible {visible[0]}")
