"""Exercise 6: the jitter buffer needed for fewer than 0.1 % of frames missed, as stalls become more common."""
import runpy
from pathlib import Path

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s09_jitter.py"), run_name="exercise")
for stall in (0.01, 0.03, 0.10):
    cost = st["costs"](stall=stall)
    missed = {b: st["play"](cost, b) for b in (0, 1, 2, 3, 4, 6, 8, 12)}
    enough = next((b for b, m in missed.items() if m < 0.001 * st["FRAMES"]), None)
    need = f"from {enough} frames ({20 * enough} ms)" if enough is not None else "not up to 12 frames"
    print(f"stalls {stall:4.0%}: missed at 0, 2, 4, 8 frames {missed[0]:6,} {missed[2]:6,} {missed[4]:6,}"
          f" {missed[8]:4,}; under 0.1 % {need}")
