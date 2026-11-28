"""Measured data for chapter 13's charts, the median of three runs of each program: the time of
s06's product in each format against the batch size, and the time of s09's dense and CSR
kernels against the sparsity. Run from the repository's root, alone on the machine; about two
minutes."""
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def runs(tmp, src, n=3):
    exe = Path(tmp) / src
    subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(exe), f"steps/{src}.cpp"], cwd=HERE,
                   check=True)
    return [subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
            for _ in range(n)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        rows = {}
        for out in runs(tmp, "s06_formats"):
            for line in out.splitlines():
                b = int(re.match(r"B +(\d+)", line)[1])
                rows.setdefault(b, []).append([float(x) for x in re.findall(r"([\d.]+) ms", line)])
        with open(OUT / "measured_formats.csv", "w", encoding="utf8") as f:
            f.write("batch,float32,int8,int4\n")
            for b, v in rows.items():
                f.write(f"{b}," + ",".join(f"{statistics.median(r[i] for r in v):.3f}"
                                           for i in range(3)) + "\n")
        rows = {}
        for out in runs(tmp, "s09_csr"):
            for m in re.finditer(r"sparsity +([\d.]+)%: dense +([\d.]+) ms, CSR +([\d.]+) ms", out):
                rows.setdefault(float(m[1]), []).append((float(m[2]), float(m[3])))
        with open(OUT / "measured_csr.csv", "w", encoding="utf8") as f:
            f.write("sparsity,dense,csr\n")
            for s, v in rows.items():
                f.write(f"{s:.1f},{statistics.median(d for d, _ in v):.3f},"
                        f"{statistics.median(c for _, c in v):.3f}\n")
    (OUT / "measured.meta").write_text(
        "laptop, Core Ultra 7 155H, one thread, median of three runs\n", encoding="utf8")


if __name__ == "__main__":
    main()
