"""Exercise 4: does the range test's reading move with the seed and with the length of the test?"""
from _step import run

ns = run("s03_peak.py", stop="steepest, lowest = range_test()")
for seed, steps in ((1, 300), (2, 300), (3, 300), (1, 150), (1, 600)):
    steepest, lowest = ns["range_test"](steps=steps, seed=seed)
    print(f"seed {seed}, {steps:3d} steps: steepest fall at {steepest:.1e}, a tenth of the lowest {lowest / 10:.1e}")
