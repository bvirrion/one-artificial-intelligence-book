"""Exercise 6: TPP from each precision NVIDIA lists for the H100 SXM, and the largest dense
16-bit rate a chip can have below each threshold of the rules."""
ROWS = {"FP8": (3958, 8), "BF16": (1979, 16), "INT8": (3958, 8)}  # stated, with sparsity
for name, (sparse, bits) in ROWS.items():
    print(f"{name:5} {sparse:5} with sparsity -> dense {sparse / 2:7.1f} x {bits:2} bits = "
          f"TPP {sparse / 2 * bits:,.0f}")
for threshold in (1600, 2400, 4800, 21000):
    print(f"TPP {threshold:>6,}: {threshold / 16:7.1f} dense 16-bit tera-operations a second")
