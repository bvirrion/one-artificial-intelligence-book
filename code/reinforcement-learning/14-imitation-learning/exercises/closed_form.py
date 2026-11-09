"""Exercise 1: the clone's exact cost in the two-state model, in closed form, against the step's sum."""
from _load import load

EPS = 0.01
ns = load("s07_quadratic.py")
for steps in (10, 100, 1000):
    closed = steps - (1 - EPS) * (1 - (1 - EPS) ** steps) / EPS
    print(f"T = {steps:4d}: closed form {closed:8.3f}, the step's sum {ns['exact_cost'](1.0, steps):8.3f}, "
          f"eps T^2 / 2 = {EPS * steps**2 / 2:7.1f}")
