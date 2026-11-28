"""Chapter 14's charts. (1) Counted bytes of one forward pass of BASE's attention, 4 heads of
32: lab.gpt's lines (s07's dispatch count) and the kernel (s06's model, which s06 checks against
the interpreter's counts), at 32 x 32 and 64 x 64 tiles, against T. (2) The largest difference
from the float64 reference of s03's kernel at every T from 1 to 130, d = 32, interpreted."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from acceptance import check  # noqa: E402
from s03_causal import attention  # noqa: E402
from s06_count import kernel_bytes  # noqa: E402
from s07_default_traffic import Traffic, gpt_lines  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name
MIB = 2**20


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    heads, d = 4, 32
    with open(OUT / "traffic.csv", "w", encoding="utf8") as f:
        f.write("T,default,kernel32,kernel64\n")
        for T in (64, 128, 256, 512, 1024, 2048):
            q, k, v = torch.randn(3, heads, T, d).unbind(0)
            with Traffic() as count:
                gpt_lines(q, k, v)
            f.write(f"{T},{count.bytes / MIB:.4f},{kernel_bytes(T, d, heads=heads) / MIB:.4f},"
                    f"{kernel_bytes(T, d, 64, 64, heads) / MIB:.4f}\n")
    with open(OUT / "sweep.csv", "w", encoding="utf8") as f:
        f.write("T,diff\n")
        for T in range(1, 131):
            f.write(f"{T},{check(attention, (2, T, 32))[0]:.3e}\n")


if __name__ == "__main__":
    main()
