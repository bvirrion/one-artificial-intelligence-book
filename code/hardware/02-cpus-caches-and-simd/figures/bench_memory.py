"""Measured data for chapter 2's charts, the median of three runs of each step: the time of a dependent load against
the working set, in random and in address order (s04), and the time of a pass against the stride (s05). Run from the
repository's root."""
import statistics
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def runs(step, n=3):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / step
        subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(exe), f"steps/{step}.cpp"], cwd=HERE, check=True)
        return [subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.splitlines()
                for _ in range(n)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    latency = {}
    for lines in runs("s04_sequential_chase"):
        for line in lines:
            words = line.replace(",", "").split()
            latency.setdefault(int(words[0]), []).append((float(words[2]), float(words[9])))
    with open(OUT / "measured_latency.csv", "w", encoding="utf8") as f:
        f.write("kib,random_ns,address_ns\n")
        for kib, v in sorted(latency.items()):
            f.write(f"{kib},{statistics.median(r for r, _ in v):.2f},{statistics.median(a for _, a in v):.2f}\n")
    stride = {}
    for lines in runs("s05_stride"):
        for line in lines[:-1]:
            words = line.split()
            stride.setdefault(int(words[1]), []).append((float(words[5]), float(words[9])))
    with open(OUT / "measured_stride.csv", "w", encoding="utf8") as f:
        f.write("stride,ms_pass,ns_touch\n")
        for s, v in sorted(stride.items()):
            f.write(f"{s},{statistics.median(m for m, _ in v):.2f},{statistics.median(t for _, t in v):.2f}\n")
    (OUT / "measured.meta").write_text("laptop, Core Ultra 7 155H, one thread, median of three runs\n", encoding="utf8")


if __name__ == "__main__":
    main()
