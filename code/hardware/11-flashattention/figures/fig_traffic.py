"""Chapter 11's charts, from s07's counted model: (1) global traffic of one head's forward
pass against T, standard against Algorithm 1 with 96 KiB on chip, d = 64; (2) Algorithm 1's
traffic at T = 4,096 against the K tile size bc, with Q tiles of 16 rows, and the largest bc
that fits in each of three on-chip sizes. Counted, never timed."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))
from pb_traffic_budget import fa1, fits  # noqa: E402
from s01_standard import standard_traffic  # noqa: E402
from s07_traffic_model import flash_traffic  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name
MIB = 2 / 2**20                                    # 2 bytes an element


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d, M = 64, 96 * 1024 // 2
    with open(OUT / "traffic_vs_T.csv", "w", encoding="utf8") as f:
        f.write("T,standard,flash\n")
        for e in range(8, 16):
            T = 2 ** e
            f.write(f"{T},{sum(standard_traffic(T, d)) * MIB:.4f},"
                    f"{flash_traffic(T, d, M) * MIB:.4f}\n")
    with open(OUT / "traffic_vs_tile.csv", "w", encoding="utf8") as f:
        f.write("bc,flash\n")
        for bc in (16, 32, 64, 128, 256, 512, 1024):
            f.write(f"{bc},{fa1(16, bc, d) * MIB:.4f}\n")
    with open(OUT / "largest_tile.csv", "w", encoding="utf8") as f:
        f.write("kib,bc,flash\n")
        for kib in (48, 96, 192):
            bc = max(b for b in (16, 32, 64, 128, 256, 512, 1024) if fits(16, b, d, kib * 512))
            f.write(f"{kib},{bc},{fa1(16, bc, d) * MIB:.4f}\n")

if __name__ == "__main__":
    main()
