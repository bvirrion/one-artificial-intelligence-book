"""s07 compiled again with other block depths KC (the k extent of a packed panel) and row blocks
MC, and once without its unroll pragmas, run at n = 1,024: the packed panel of B, KC x 16
floats, must stay in L1 while the six-row panels of A stream past it, and the MC x KC block of
A in L2. Measured on this laptop, one thread: the best of three rounds through all the cases,
each the best of five runs."""
import re
import subprocess
import tempfile
from pathlib import Path

from common import build

CASES = [(kc, mc, ()) for kc, mc in ((32, 120), (128, 120), (256, 120), (512, 120), (2048, 120),
                                     (256, 24), (256, 480), (256, 1200))]
CASES.append((256, 120, (("#pragma GCC unroll 6\n", ""),)))
with tempfile.TemporaryDirectory() as tmp:
    exes = [build("s07_microkernel.cpp", ["-O2"], Path(tmp) / f"m{i}",
                  [("KC = 256, MC = 120", f"KC = {kc}, MC = {mc}"), *extra])
            for i, (kc, mc, extra) in enumerate(CASES)]
    best = [0.0] * len(CASES)
    for _ in range(3):                                 # three rounds through every case
        for i, exe in enumerate(exes):
            out = subprocess.run([str(exe), "1024"], capture_output=True, text=True,
                                 check=True).stdout
            best[i] = max(best[i], float(re.search(r"([\d.]+) GFLOP/s", out)[1]))
    for (kc, mc, extra), rate in zip(CASES, best, strict=True):
        label = ", no unroll" if extra else ""
        print(f"KC {kc:4d}, MC {mc:4d}{label}: B panel {kc * 16 * 4 // 1024:4d} KiB, A block"
              f" {mc * kc * 4 // 1024:5d} KiB, {rate:6.1f} GFLOP/s")
