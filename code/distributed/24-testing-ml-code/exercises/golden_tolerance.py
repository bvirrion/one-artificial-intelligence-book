"""Exercise 6: how far apart are the two kernels' answers, and how does the gap grow with training? The sum of the
weights after 20, 60 and 200 steps, with and without vector instructions."""
import os
import subprocess
import sys
from pathlib import Path

STEP = Path(__file__).resolve().parents[1] / "steps" / "s09_digits.py"
for steps in (20, 60, 200):
    sums = [float(subprocess.run([sys.executable, STEP, str(steps)], capture_output=True, text=True, check=True,
                                 env={**os.environ, "ATEN_CPU_CAPABILITY": c}).stdout) for c in ("avx2", "default")]
    print(f"{steps:3d} steps: {sums[0]!r} and {sums[1]!r}, relative gap {abs(sums[0] - sums[1]) / abs(sums[0]):.1e}")
