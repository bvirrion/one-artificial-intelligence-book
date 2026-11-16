"""Exercise 1: focal length in pixels from a lens and a sensor, and the fields of view."""
import math

f_mm, pitch_um, width, height = 4.0, 2.0, 4000, 3000
f_px = f_mm / (pitch_um / 1000)
print(f"focal length {f_px:.0f} pixels")
print(f"horizontal field of view {math.degrees(2 * math.atan(width / 2 / f_px)):.2f} degrees")
print(f"vertical field of view {math.degrees(2 * math.atan(height / 2 / f_px)):.2f} degrees")
print(f"the chapter's camera, f = 56 on 64 pixels: {math.degrees(2 * math.atan(32 / 56)):.2f} degrees")
