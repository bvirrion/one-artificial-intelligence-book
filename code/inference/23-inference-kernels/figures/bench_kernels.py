"""Measured data for chapter 23's charts, the median of five runs each: step 1's share of a token by part, step 2's
nanoseconds a dot by flags with step 5's hand-written kernel beside them, and the milliseconds a vector of steps 9
and 10, by batch and by thread."""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
FLAGS = ["O2", "O3", "haswell", "assoc", "fastmath"]  # the rows of step 2, in order


def output(step, tmp):
    if step.endswith(".sh"):
        cmd = ["bash", f"steps/{step}"]
    else:
        exe = Path(tmp) / step
        subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(exe), f"steps/{step}"], cwd=HERE, check=True)
        cmd = [str(exe)]
    return subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, check=True).stdout.splitlines()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    share, flags, batch, threads = {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(5):
            for line in output("s01_where.cpp", tmp)[1:-1]:
                name, _, pct = line.rpartition(" ")
                share.setdefault(name.rsplit(None, 1)[0].strip().replace(",", ""), []).append(float(pct.rstrip("%")))
            for name, line in zip(FLAGS, output("s02_flags.sh", tmp), strict=True):
                flags.setdefault(name, []).append(float(line.split("ns a call")[0].split()[-1]))
            avx2 = output("s05_intrinsics.cpp", tmp)[2]
            flags.setdefault("avx2", []).append(float(avx2.split("ns a dot")[0].split()[-1]))
            for line in output("s09_batch.cpp", tmp):
                b = int(line.split(":")[0].split()[1])
                batch.setdefault(b, []).append(float(line.split("ms a pass,")[1].split()[0]))
            for line in output("s10_threads.cpp", tmp):
                threads.setdefault(int(line.split()[0]), []).append(float(line.split()[2]))
    rows = ["part,share"] + [f"{name},{np.median(v):.1f}" for name, v in share.items()]
    (OUT / "measured_share.csv").write_text("\n".join(rows) + "\n")
    rows = ["flags,ns"] + [f"{name},{np.median(v):.0f}" for name, v in flags.items()]
    (OUT / "measured_flags.csv").write_text("\n".join(rows) + "\n")
    for name, runs in (("batch", batch), ("threads", threads)):  # ms a vector, ms a pass
        rows = ["n,ms"] + [f"{n},{np.median(v):.2f}" for n, v in runs.items()]
        (OUT / f"measured_{name}.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
