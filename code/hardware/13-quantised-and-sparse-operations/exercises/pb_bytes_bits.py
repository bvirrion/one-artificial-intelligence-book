"""The bytes and the bits: s06 run three times, the best time of each format at each batch size,
the measured speedup of int8 and int4 over float32 against the ratio of bytes the roofline
predicts at batch 1 (s01), and the first batch size at which each speedup falls below 1.2.
Measured on this laptop, one thread; about a minute."""
import re
import subprocess
import tempfile
from pathlib import Path

from common import build

R = K = 8192
BYTES = {"float32": 4 * R * K, "int8": R * K + 4 * R, "int4": R * K // 2 + 4 * R}
with tempfile.TemporaryDirectory() as tmp:
    exe = build("s06_formats.cpp", ["-O2"], Path(tmp) / "formats")
    best = {}
    for _ in range(3):
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            b = int(re.match(r"B +(\d+)", line)[1])
            t = [float(x) for x in re.findall(r"([\d.]+) ms", line)]
            best[b] = [min(x, y) for x, y in zip(best.get(b, t), t, strict=True)]
for b, (tf, t8, t4) in best.items():
    print(f"B {b:2d}: float32 {tf:7.2f} ms, int8 x{tf / t8:4.2f}, int4 x{tf / t4:4.2f}")
tf, t8, t4 = best[1]
for name, t in (("int8", t8), ("int4", t4)):
    gone = next((b for b, row in best.items() if row[0] / row[1 if name == "int8" else 2] < 1.2),
                None)
    print(f"{name}: measured x{tf / t:4.2f} at B = 1 against bytes ratio"
          f" x{BYTES['float32'] / BYTES[name]:4.2f}; below x1.2 from B = {gone}")
