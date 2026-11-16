import numpy as np

# A cube of side 0.5 m in the camera's frame: x to the right, y down, z forward, in metres.
CUBE = np.array([[x, y, z] for x in (-0.25, 0.25) for y in (-0.25, 0.25) for z in (0.0, 0.5)])


def pinhole(points):
    """Where each point lands on the plane z = 1: (x / z, y / z)."""
    return points[:, :2] / points[:, 2:3]


for distance in (1.0, 4.0):
    image = pinhole(CUBE + [0.0, 0.0, distance])
    near, far = image[0::2], image[1::2]
    print(f"cube {distance:.0f} m away: near face {np.ptp(near[:, 0]):.3f} wide, "
          f"far face {np.ptp(far[:, 0]):.3f} wide")
    for (x, y, z), (u, v) in zip(CUBE[:4] + [0, 0, distance], image[:4], strict=True):
        print(f"  corner ({x:+.2f}, {y:+.2f}, {z:.2f}) -> ({u:+.3f}, {v:+.3f})")
