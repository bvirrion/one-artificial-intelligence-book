"""Three published parts in one table, from the chapter's dated boxes: the matrix units, the
memory, the peak, and the FLOPs each can do per byte read from its main memory."""
PARTS = [  # name, matrix units, on-chip memory, main memory, bytes/s, peak ops/s, format
    ("TPU v1 (2015)", "1 of 256 x 256", "28 MiB", "8 GiB DDR3", 34e9, 92e12, "int8"),
    ("TPU v4", "8 of 128 x 128", "not given", "32 GiB HBM2", 1200e9, 275e12, "bf16"),
    ("A100 40GB", "432 tensor cores", "40 MB L2", "40 GB HBM2", 1555e9, 312e12, "fp16"),
]
print(f"{'part':14s} {'matrix units':17s} {'on chip':10s} {'memory':12s} {'GB/s':>6s} "
      f"{'peak T':>7s}  ops a byte")
for name, units, chip, mem, bw, peak, fmt in PARTS:
    print(f"{name:14s} {units:17s} {chip:10s} {mem:12s} {bw / 1e9:6,.0f} {peak / 1e12:5.0f} "
          f"{fmt:4s} {peak / bw:6,.0f}")
