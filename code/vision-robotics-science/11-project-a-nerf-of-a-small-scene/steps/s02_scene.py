"""The room and its cameras: 40 on a ring, the held-out ones, and how many pixels of each
surface every camera sees; the table top is where the ring and the view from above differ."""
import numpy as np
from roomnerf import SURFACES, TOP, cameras, held_out, surfaces


def elevation(cam):
    """Degrees above the table top's plane at which the camera looks down on its centre."""
    eye = -cam.R.T @ cam.t
    return float(np.degrees(np.arctan2(eye[2] - TOP, np.hypot(eye[0], eye[1]))))


groups = {"training ring": cameras(), **{f"held-out {k}": v for k, v in held_out().items()}}
header = "".join(f"{s:>11}" for s in SURFACES[1:])
print(f"{'cameras':<16}{'n':>3}{'degrees up':>11}{header}")
for name, cams in groups.items():
    counts = np.mean([np.bincount(surfaces(c).ravel(), minlength=6) for c in cams], 0)
    print(f"{name:<16}{len(cams):>3}{elevation(cams[0]):>11.1f}"
          + "".join(f"{x:>11.0f}" for x in counts[1:]))
