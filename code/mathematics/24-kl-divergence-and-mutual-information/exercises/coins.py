"""Exercise: KL between two coins, both ways, in bits and nats."""
import numpy as np

p, q = np.array([0.3, 0.7]), np.array([0.5, 0.5])
forward = (p * np.log(p / q)).sum()
backward = (q * np.log(q / p)).sum()
print(f"KL(p || q) = {forward:.4f} nats = {forward / np.log(2):.4f} bits")
print(f"KL(q || p) = {backward:.4f} nats = {backward / np.log(2):.4f} bits")
print(f"1 - H(p) = {1 + (p * np.log2(p)).sum():.4f} bits")
