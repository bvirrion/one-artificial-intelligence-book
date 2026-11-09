"""Exercise 2: the two terms of Theorem 1 on the river, and where the first overtakes the second."""
import numpy as np

H, S, A, delta = 20, 6, 2, 0.05
for K in (10**4, 10**6, 10**8, 10**10, 10**12):
    L = np.log(5 * H * S * A * K * H / delta)
    first, second = 20 * H**1.5 * L * np.sqrt(S * A * K), 250 * H**2 * S**2 * A * L**2
    print(f"K = {K:.0e}: L = {L:.1f}, first term {first:.3g}, second {second:.3g}, "
          f"bound / (K H) {(first + second) / (K * H):.3g}")
