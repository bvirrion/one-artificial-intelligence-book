"""s06 compiled again with 512 rows instead of 8,192, so that the weights fit in the caches
(int4 2 MiB, int8 4 MiB, float32 16 MiB, against 2 MiB of L2 and 24 MiB of L3): when the bytes
no longer come from memory, what does each format cost? Measured on this laptop, one thread,
the best of three rounds of s06's own best-of-five."""
import re
import subprocess
import tempfile
from pathlib import Path

from common import build

with tempfile.TemporaryDirectory() as tmp:
    exe = build("s06_formats.cpp", ["-O2"], Path(tmp) / "small",
                [("constexpr int R = 8192, K = 8192;", "constexpr int R = 512, K = 8192;"),
                 ("%7.2f ms", "%8.4f ms")])
    best = {}
    for _ in range(3):
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            b = int(re.match(r"B +(\d+)", line)[1])
            t = [float(x) for x in re.findall(r"([\d.]+) ms", line)]
            best[b] = [min(x, y) for x, y in zip(best.get(b, t), t, strict=True)]
for b, (tf, t8, t4) in best.items():
    print(f"B {b:2d}: float32 {tf:7.4f} ms, int8 {t8:6.4f} ms (x{tf / t8:4.2f}),"
          f" int4 {t4:6.4f} ms (x{tf / t4:4.2f})")
