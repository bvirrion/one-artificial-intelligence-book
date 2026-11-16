"""Exercise 1: depth from disparity by hand, f = 140 pixels, b = 0.2 m, and what a quarter
of a pixel of disparity error does at 2 m and at 8 m."""
F, B = 140.0, 0.2
for d in (14.0, 10.0, 3.5):
    print(f"d = {d:4.1f} pixels: Z = f b / d = {F * B / d:.3f} m")
for z in (2.0, 8.0):
    d = F * B / z
    lo, hi = F * B / (d + 0.25), F * B / (d - 0.25)
    print(f"Z = {z} m: d = {d:.2f}; d +/- 0.25 gives {lo:.3f} to {hi:.3f} m;"
          f" rule Z^2 0.25 / (f b) = {z ** 2 * 0.25 / (F * B):.3f} m")
