import numpy as np

start = np.array([0.0, 0.0])
east = np.array([1.0, 0.0])
north = np.array([0.0, 1.0])

route = [3 * east, 2 * north, -1 * east]
position = start
for step in route:
    position = position + step
    print("step", step, "now at", position)
print("all at once:", start + 3 * east + 2 * north - east)

p, q = np.array([1.0, 2.0]), np.array([4.0, 6.0])
print("from p to q:", q - p)
print("halfway:", p + 0.5 * (q - p), "or", (p + q) / 2)
