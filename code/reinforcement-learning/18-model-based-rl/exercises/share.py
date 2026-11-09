"""Exercise 1: the one-step errors of s01 and s02 as shares of the next observation and of the change."""
import numpy as np

size_next, size_change = np.array([0.81, 0.587, 3.212]), np.array([0.1097, 0.1165, 0.4722])
for name, err in (("next obs, raw inputs (s01)", np.array([0.0115, 0.012, 0.0219])),
                  ("change, standardised (s02)", np.array([0.0018, 0.0021, 0.02]))):
    print(f"{name}: share of the next obs {np.round(100 * err / size_next, 1)}%; "
          f"share of the change {np.round(100 * err / size_change, 1)}%")
