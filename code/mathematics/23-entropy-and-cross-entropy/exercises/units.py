"""Exercise: one entropy in three units."""
import numpy as np

h_bits = 4.2776
print(f"{h_bits} bits = {h_bits * np.log(2):.4f} nats = {h_bits * np.log10(2):.4f} decimal digits")
for k in (2, 26, 50):
    print(f"uniform over {k:>2}: {np.log2(k):.4f} bits = {np.log(k):.4f} nats")
