"""Exercise 3: how many pixels one 15 cm stripe of the table top covers, measured along the
line from a camera's foot to the table's centre, for a ring camera and for the camera above."""
import _load  # noqa: F401
import numpy as np
from roomnerf import TOP, cameras, held_out

for name, cam in (("ring", cameras()[0]), ("above", held_out()["above"][0])):
    eye = -cam.R.T @ cam.t
    toward = -eye[:2] / np.linalg.norm(eye[:2])            # from the camera's foot to the centre
    edges = np.array([[*(toward * s), TOP] for s in (-0.075, 0.075)])
    uv, _, _ = cam.project(edges)
    print(f"{name}: a 15 cm stripe covers {np.linalg.norm(uv[1] - uv[0]):.2f} px")
