import numpy as np

# A cube of side 0.5 m in the camera's frame: x to the right, y down, z forward, in metres.
CUBE = np.array([[x, y, z] for x in (-0.25, 0.25) for y in (-0.25, 0.25) for z in (0.0, 0.5)])


def pinhole(points):
    """Where each point lands on the plane z = 1: (x / z, y / z)."""
    return points[:, :2] / points[:, 2:3]


def homogeneous(points):
    """Append a 1 to each point: (x, y, z) -> (x, y, z, 1)."""
    return np.hstack([points, np.ones((len(points), 1))])


def project(P, points):
    """Multiply by a 3 x 4 matrix, then divide by the last coordinate."""
    h = homogeneous(points) @ P.T
    return h[:, :2] / h[:, 2:3]


P = np.hstack([np.eye(3), np.zeros((3, 1))])  # [I | 0]: the plane z = 1, camera at the origin


for distance in (1.0, 4.0):
    image = project(P, CUBE + [0.0, 0.0, distance])
    assert np.allclose(image, pinhole(CUBE + [0.0, 0.0, distance]))
    near, far = image[0::2], image[1::2]
    print(f"cube {distance:.0f} m away: near face {np.ptp(near[:, 0]):.3f} wide, "
          f"far face {np.ptp(far[:, 0]):.3f} wide")
    for (x, y, z), (u, v) in zip(CUBE[:4] + [0, 0, distance], image[:4], strict=True):
        print(f"  corner ({x:+.2f}, {y:+.2f}, {z:.2f}) -> ({u:+.3f}, {v:+.3f})")
h = homogeneous(CUBE[:1] + [0.0, 0.0, 1.0])[0] @ P.T  # the first corner, (x, y, z) on its way
for scale in (1.0, 3.0, -0.5):
    x, y, w = scale * h
    print(f"{scale:+.1f} times: ({x:+.3f}, {y:+.3f}, {w:+.3f})"
          f" -> ({x / w:+.3f}, {y / w:+.3f})")
