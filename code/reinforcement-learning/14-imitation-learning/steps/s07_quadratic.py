import numpy as np

# Two kinds of state: on the expert's path, and off it. The expert never leaves the path and pays nothing.
# A learner errs with probability EPS in the states it was trained on; an error takes it off the path,
# and every step off the path costs 1. Cloning trains only on the path: off it, the learner never finds
# its way back. DAgger also trains on the states its own policy reaches: off the path it too errs with
# probability EPS, and otherwise steps back on.
EPS = 0.01


def exact_cost(stay_off, steps):
    """Expected total cost over steps, starting on the path, by the distribution over the two kinds."""
    leave = np.array([[1 - EPS, EPS], [1 - stay_off, stay_off]])  # rows: from on, from off
    p, total = np.array([1.0, 0.0]), 0.0
    for _ in range(steps):
        p = p @ leave
        total += p[1]  # cost 1 for each step that ends off the path
    return total


print(f"error rate {EPS} on the states each learner was trained on")
print("     T   cloning   eps T^2   DAgger    eps T")
for steps in (10, 50, 100, 200, 500, 1000):
    clone, dagger = exact_cost(1.0, steps), exact_cost(EPS, steps)
    print(f"{steps:6d}  {clone:8.2f}  {EPS * steps**2:8.1f}  {dagger:7.2f}  {EPS * steps:7.2f}")
