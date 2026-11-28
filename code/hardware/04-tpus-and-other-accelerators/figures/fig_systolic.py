"""Chapter 4's charts, counted on the chapter's systolic-array simulator: utilisation against the
rows M for three array sizes (one pass, weights in place), and the share of padded MACs against
the width N of the weights on a 128 x 128 array."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from systolic_array import SystolicArray  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with open(OUT / "utilisation.csv", "w", encoding="utf8") as f:
        f.write("rows,n32,n128,n256\n")
        for M in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            row = []
            for n in (32, 128, 256):
                array = SystolicArray(n)
                array.tile(rng.standard_normal((M, n)), rng.standard_normal((n, n)))
                row.append(f"{array.counts.utilisation:.4f}")
            f.write(f"{M},{','.join(row)}\n")
    with open(OUT / "padding.csv", "w", encoding="utf8") as f:
        f.write("width,padding\n")
        A = rng.standard_normal((1, 128))
        for N in range(96, 401, 4):
            for N_ in (N, N + 1) if N % 128 == 0 else (N,):
                array = SystolicArray(128)
                array.matmul(A, rng.standard_normal((128, N_)), load_beats=0)
                f.write(f"{N_},{1 - array.counts.useful / array.counts.busy:.4f}\n")


if __name__ == "__main__":
    main()
