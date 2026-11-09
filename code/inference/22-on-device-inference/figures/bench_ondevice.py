"""Measured data for chapter 22's charts: step 3's load and first-token times for the width-512 file, read or
mapped, warm or cold, the median of five runs each; and step 6's tokens a second over 60 s, one run."""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def build(step, tmp):
    exe = Path(tmp) / step
    subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(exe), f"steps/{step}.cpp"], cwd=HERE, check=True)
    return exe


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        runs = {}
        for _ in range(5):
            text = subprocess.run([build("s03_map", tmp)], cwd=HERE, capture_output=True, text=True,
                                  check=True).stdout
            for line in text.splitlines()[2:]:
                f = line.split()
                if f[0] == "width512":
                    runs.setdefault((f[1], f[2]), []).append((float(f[3]), float(f[4])))
        rows = ["case,load,first"]
        for (how, page), values in runs.items():
            load, first = np.median(np.array(values), axis=0)
            rows.append(f"{how} {page},{load:.2f},{first:.2f}")
        (OUT / "measured_load.csv").write_text("\n".join(rows) + "\n")
        text = subprocess.run([build("s06_sustained", tmp)], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout
    rows = ["end,rate"]
    for line in text.splitlines()[1:13]:
        span, rate = line.split()
        rows.append(f"{span.split('-')[1]},{rate}")
    (OUT / "measured_sustained.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
