"""When does a weight-stationary array wait for memory? Each tile of weights is used once per
row of A, then replaced. With the first TPU's published figures: the beats to load a 256 x 256
tile of 8-bit weights, against the rows that must use it to cover that time."""
n, CLOCK_HZ, BANDWIDTH = 256, 700e6, 34e9     # Jouppi et al. 2017: array, clock, DRAM
load = n * n / (BANDWIDTH / CLOCK_HZ)           # beats to bring in one tile of weights
print(f"{BANDWIDTH / CLOCK_HZ:.1f} bytes a beat: a {n} x {n} tile of int8 weights "
      f"takes {load:,.0f} beats to load")
print("rows using each tile    utilisation at most")
for rows in (8, 64, 200, 512, 1349, 2048):
    print(f"{rows:21d} {min(1.0, rows / load):12.1%}")
