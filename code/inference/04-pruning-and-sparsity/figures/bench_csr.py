"""Measured data for chapter 4's kernel chart: steps/s10_csr.cpp built with -O2 and with -O3 -march=native
-ffast-math, dense and CSR microseconds against the share of zeros. Not run by tools/figdata.sh: its digits
depend on the machine and on its load."""
import os
import platform
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
FLAGS = {"o2": ["-O2"], "o3": ["-O3", "-march=native", "-ffast-math"]}


def run(flags):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "csr"
        subprocess.run(["g++", "-std=c++20", *flags, "-o", str(exe), str(HERE / "steps" / "s10_csr.cpp")], check=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    rows = [line.split() for line in out.splitlines()[1:]]
    return {r[0].rstrip("%"): (r[1], r[2]) for r in rows}


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    OUT.mkdir(parents=True, exist_ok=True)
    results = {name: run(flags) for name, flags in FLAGS.items()}
    with (OUT / "measured_csr.csv").open("w") as f:
        f.write("zeros,dense_o2,csr_o2,dense_o3,csr_o3\n")
        for zeros in results["o2"]:
            f.write(f"{zeros}," + ",".join(",".join(results[n][zeros]) for n in FLAGS) + "\n")
    version = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    (OUT / "measured_csr.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; {version}\n",
        encoding="utf8")


if __name__ == "__main__":
    main()
