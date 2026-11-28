"""Measured data for chapter 12's charts, the median of three runs of each program: GFLOP/s of
each rung of the ladder against n (s01, s04 at -O2 and vectorised, s07, numpy), and GFLOP/s of
the vectorised blocked kernel (s05) against the tile size at n = 256, 1,024 and 2,048. Run from
the repository's root, alone on the machine; it takes about three minutes."""
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from lab.timing import measure

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name
SIZES = (128, 256, 512, 768, 1024, 1536, 2048)


def build(tmp, src, flags):
    exe = Path(tmp) / f"{src}{len(flags)}"
    subprocess.run(["g++", "-std=c++20", *flags, "-o", str(exe), f"steps/{src}.cpp"], cwd=HERE,
                   check=True)
    return exe


def rates(exe, n, pattern, runs=3):
    out = []
    for _ in range(runs):
        lines = subprocess.run([str(exe), str(n)], capture_output=True, text=True,
                               check=True).stdout.splitlines()
        out.append({m.group(1) if m.groups() else "": float(re.search(r"([\d.]+) GFLOP/s", x)[1])
                    for x in lines if (m := re.search(pattern, x))})
    return {k: statistics.median(r[k] for r in out) for k in out[0]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        naive = build(tmp, "s01_naive", ["-O2"])
        blocked = build(tmp, "s04_blocked", ["-O2"])
        vector = build(tmp, "s04_blocked", ["-O3", "-mavx2", "-mfma"])
        micro = build(tmp, "s07_microkernel", ["-O2"])
        with open(OUT / "measured_ladder.csv", "w", encoding="utf8") as f:
            f.write("n,naive,ikj,vectorised,blocked,micro,blas\n")
            for n in SIZES:
                g = np.random.default_rng(0)
                a, b = (g.standard_normal((n, n), dtype=np.float32) for _ in range(2))
                t = measure(lambda a=a, b=b: a @ b, repeat=15, warmup=3).median
                slow = rates(naive, n, "ijk")[""] if n <= 1024 else float("nan")
                fast = rates(vector, n, r"tile +(0|256):")
                f.write(f"{n},{slow:.2f},{rates(blocked, n, 'tile   0')['']:.2f},{fast['0']:.2f},"
                        f"{fast.get('256', fast['0']):.2f},{rates(micro, n, 'micro')['']:.2f},"
                        f"{2 * n**3 / t / 1e9:.2f}\n")
        with open(OUT / "measured_tiles.csv", "w", encoding="utf8") as f:
            f.write("tile,n256,n1024,n2048\n")
            cols = [rates(vector, n, r"tile +(\d+):") for n in (256, 1024, 2048)]
            for tile in cols[0]:
                f.write(f"{tile}," + ",".join(f"{c[tile]:.2f}" for c in cols) + "\n")
    (OUT / "measured.meta").write_text(
        "laptop, Core Ultra 7 155H, one thread, median of three runs\n", encoding="utf8")


if __name__ == "__main__":
    main()
