"""The weekend problem: a dashcam, where the road lands, a sign's distance, the barrel, a check."""
import math

import numpy as np

F, CX, CY, HEIGHT = 1000.0, 640.0, 360.0, 1.3  # pixels, pixels, pixels, metres above the road

print("Part I")
for z in (10.0, 20.0, 40.0):
    u, v = F * 1.8 / z + CX, F * HEIGHT / z + CY
    print(f"  marking 1.8 m right, {z:.0f} m ahead: pixel ({u:.1f}, {v:.1f})")
print(f"  row 490 -> distance {F * HEIGHT / (490 - CY):.2f} m; row 370 -> {F * HEIGHT / (370 - CY):.2f} m")
print(f"  horizon after a 3 degree pitch down: row {CY - F * math.tan(math.radians(3)):.1f}")

print("Part II")
H = 0.75
print(f"  f from a 0.75 m sign 50 pixels tall at 15 m: {50 * 15 / H:.0f} pixels")
print(f"  a 25-pixel sign: {F * H / 25:.1f} m")
for z in (10.0, 30.0, 60.0):
    h = F * H / z
    print(f"  at {z:.0f} m: h = {h:.2f} pixels; one pixel less -> {F * H / (h - 1):.2f} m,"
          f" one more -> {F * H / (h + 1):.2f} m; first order {z * z / (F * H):.2f} m")
print(f"  sign height taken as 0.60 m: every distance times {0.60 / 0.75:.2f}")

print("Part III")
k1 = -0.1
for r in (0.1, 0.3, 0.6):
    rd = r * (1 + k1 * r * r)
    print(f"  r = {r:.1f}: r_d = {rd:.4f}, moved {F * (r - rd):.2f} pixels;"
          f" local scale 1 + 3 k1 r^2 = {1 + 3 * k1 * r * r:.4f}")
rd, r = 0.5784, 0.5784
for i in range(1, 4):
    r -= (r * (1 + k1 * r * r) - rd) / (1 + 3 * k1 * r * r)
    print(f"  Newton {i}: r = {r:.6f}")

print("Part IV")
truth = np.array([[820.0, 490.0], [730.0, 425.0], [685.0, 392.5], [460.0, 490.0]])
measured = np.array([[820.4, 489.7], [729.5, 425.3], [685.2, 392.9], [460.6, 489.6]])
err = np.linalg.norm(measured - truth, axis=1)
print("  errors " + " ".join(f"{e:.3f}" for e in err) + f"; root mean square {np.sqrt((err**2).mean()):.3f}")
for df in (0.02,):
    print(f"  f {100 * df:.0f} % too long: the rule's distances {100 * df:.0f} % too far;"
          f" a marking at 20 m lands at row {F * (1 + df) * HEIGHT / 20 + CY:.1f} instead of 425.0")
print(f"  budget at 30 m, h 1 pixel, H 2 %, f 1 %: {100 * (1 / 25 + 0.02 + 0.01):.1f} % ="
      f" {30 * (1 / 25 + 0.02 + 0.01):.2f} m")
