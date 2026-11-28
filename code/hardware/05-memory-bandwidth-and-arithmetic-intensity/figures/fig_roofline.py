"""Chapter 5's charts. The laptop's roofline with the kernels s07 measured (read from its captured
output) and the L2 roof s03 measured; predicted against measured times from s08; and two
accelerators' published roofs with decode and training points computed as in s10."""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.roofline import Roof, intensity  # noqa: E402
from laptop_roof import laptop_roof  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name
GRID = np.logspace(-2, 4, 61)  # FLOP per byte


def rows(stem):
    lines = (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()
    return [line for line in lines[3:] if line.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    roof = laptop_roof()
    l2 = float(re.search(r"triad .* ([\d.]+) GB/s", (HERE / "outputs" / "s03_small_arrays.txt")
                         .read_text()).group(1)) * 1e9
    l2_roof = Roof(roof.peak_flops, l2, "L2")
    with open(OUT / "roof.csv", "w", encoding="utf8") as f:
        f.write("intensity,dram,l2\n")
        for i in GRID:
            f.write(f"{i:.5g},{roof.attainable(i) / 1e9:.5g},{l2_roof.attainable(i) / 1e9:.5g}\n")
    with open(OUT / "points.csv", "w", encoding="utf8") as f:
        f.write("kernel,intensity,gflops\n")
        for line in rows("s07_roofline"):
            name, rest = line[:13].strip(), line[13:].split()
            f.write(f"{name.replace(',', '')},{rest[0]},{rest[1]}\n")
    with open(OUT / "predicted.csv", "w", encoding="utf8") as f:
        f.write("kernel,predicted,measured\n")
        for line in rows("s08_predict"):
            name, rest = line[:13].strip(), line[13:].split()
            f.write(f"{name.replace(',', '')},{rest[1]},{rest[3]}\n")
    accelerators = {"a100": Roof(312e12, 1555e9), "tpu": Roof(275e12, 1200e9)}
    with open(OUT / "accelerators.csv", "w", encoding="utf8") as f:
        f.write("intensity,a100,tpu\n")
        for i in GRID:
            f.write(f"{i:.5g},{accelerators['a100'].attainable(i) / 1e12:.5g},"
                    f"{accelerators['tpu'].attainable(i) / 1e12:.5g}\n")
    d, ff, tokens = 4096, 16384, 4096
    with open(OUT / "accelerator_points.csv", "w", encoding="utf8") as f:
        f.write("point,intensity,a100\n")
        for name, m in (("decode 1", 1), ("decode 8", 8), ("decode 64", 64), ("training", tokens)):
            i = intensity(2 * m * d * ff, 2 * (d * ff + m * d + m * ff))
            f.write(f"{name},{i:.4g},{accelerators['a100'].attainable(i) / 1e12:.4g}\n")


if __name__ == "__main__":
    main()
