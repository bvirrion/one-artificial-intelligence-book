"""Rotation by an angle: its columns are where the axes land."""
import numpy as np

F = np.array([
    [0, 0], [1, 0], [1, 2], [2, 2], [2, 3],
    [1, 3], [1, 4], [3, 4], [3, 5], [0, 5],
], dtype=float)


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s, c]])


def turned_by(points, image):
    """Angle in degrees from the first point's direction to its image."""
    before = np.arctan2(points[1], points[0])
    after = np.arctan2(image[1], image[0])
    return np.degrees((after - before + np.pi) % (2 * np.pi) - np.pi)


R = rotation(np.radians(30))
print(R.round(4))
rotated = (R @ F.T).T
corner, image = F[8], rotated[8]
print("corner", corner, "goes to", image.round(4))
print("lengths:", round(np.linalg.norm(corner), 4), round(np.linalg.norm(image), 4))
print("turned by", round(turned_by(corner, image), 4), "degrees")

by_rows = F @ R
print("F @ R turned by", round(turned_by(corner, by_rows[8]), 4), "degrees")
print("same as (R.T @ F.T).T:", np.allclose(by_rows, (R.T @ F.T).T))
print("same as (R @ F.T).T:  ", np.allclose(by_rows, (R @ F.T).T))
print("R.T =")
print(R.T.round(4))
