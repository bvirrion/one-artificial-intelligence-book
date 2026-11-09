"""Exercise 1: what logging costs a day, in bytes, for a fleet of workers."""
STEP = 0.21  # seconds
for workers, lines_per_step, size in ((1000, 1, 43), (1000, 5, 200), (10_000, 5, 200), (10_000, 1, 43)):
    per_day = 86400 / STEP * workers * lines_per_step * size
    print(f"{workers:6,} workers, {lines_per_step} lines of {size:3d} bytes a step: {per_day / 1e9:8.1f} GB a day, "
          f"{per_day / 86400 / 1e6:6.1f} MB a second")
