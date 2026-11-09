"""A matrix that keeps no direction."""
import numpy as np

t = np.radians(30)
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
values, vectors = np.linalg.eig(R)
print("eigenvalues:", values.round(4))
print("their sizes:", np.abs(values).round(4))
print("angle of the first, degrees:", np.degrees(np.angle(values[0])).round(4))
print("first vector:", vectors[:, 0].round(4))
