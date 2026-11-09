"""Exercise 1: the exact gradient of s01 against finite differences, and the sum of its parts."""
import numpy as np
from common import MEANS, exact_gradient, policy

theta, h = np.array([2.0, 0.0]), 1e-6
fd = np.array([(policy(theta + h * e) @ MEANS - policy(theta - h * e) @ MEANS) / (2 * h) for e in np.eye(2)])
print(f"exact {exact_gradient(theta).round(6)}, finite differences {fd.round(6)}")
print(f"sum of the parts {exact_gradient(theta).sum():.1e}; J at theta and at theta + 5: "
      f"{policy(theta) @ MEANS:.6f} {policy(theta + 5) @ MEANS:.6f}")
