"""Exercise 6: the replay window: train on the last 1, 5 or 20 iterations' games."""
from _load import load

ns = load("s09_noise.py")
for window in (1, 5, 20):
    change = ("updates=200, window=5,", f"updates=200, window={window},") if window != 5 else ()
    log = ns["trained"](0, *change)[1]
    print(f"window {window:2d}: wrong in " + " ".join(f"{row[3]:.0%}" for row in log[4::5]) + " raw at iterations 5, "
          "10, 15, 20; " + " ".join(f"{row[4]:.0%}" for row in log[4::5]) + " with search")
