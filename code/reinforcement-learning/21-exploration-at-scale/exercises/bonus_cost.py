"""Exercise 2: when does the count bonus of a right move fall below its cost?"""
import numpy as np

N, beta = 20, 0.1
cost = 0.01 / N
n = int(np.ceil((beta / cost) ** 2))
print(f"N {N}, beta {beta}: cost of a right move {cost}; beta / sqrt(n) < cost from n = {n:,} visits")
print(f"bonus collected over those visits: about 2 beta sqrt(n) = {2 * beta * np.sqrt(n):.1f}, "
      f"exactly {sum(beta / np.sqrt(k) for k in range(1, n + 1)):.1f}")
print(f"with beta 0.01: from n = {int(np.ceil((0.01 / cost) ** 2)):,}")
