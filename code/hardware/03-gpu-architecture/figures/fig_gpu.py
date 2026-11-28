"""Chapter 3's charts, counted: sectors per warp request against the stride of a float gather on lab.gpusim, and
resident warps per SM against registers per thread under the published compute capability 8.0 limits."""
from pathlib import Path

import numpy as np
from lab.gpusim import CC80, Device, occupancy

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def gather(t, x, y, stride):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    y[i] = x[i * stride]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = Device()
    x, y = dev.array(np.ones(64 * 256, dtype=np.float32)), dev.empty(256)
    with open(OUT / "sectors.csv", "w", encoding="utf8") as f:
        f.write("stride,sectors,used\n")
        for stride in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
            c = dev.launch(gather, 2, 128, x, y, stride)
            f.write(f"{stride},{c.global_load_sectors / c.global_load_requests:g},"
                    f"{c.global_load_bytes / (c.global_load_sectors * 32):.4f}\n")
    with open(OUT / "occupancy.csv", "w", encoding="utf8") as f:
        f.write("registers,warps128,warps256,warps1024\n")
        for regs in range(16, 256, 8):
            row = [occupancy(CC80, b, regs, 0)["warps_per_sm"] for b in (128, 256, 1024)]
            f.write(f"{regs},{row[0]},{row[1]},{row[2]}\n")


if __name__ == "__main__":
    main()
