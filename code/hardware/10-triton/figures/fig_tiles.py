"""Chapter 10's chart: panels of A and B that a wave of programs needs at once, on a 16 x 16
grid of C tiles, for waves of 8 to 128 programs, in row-major order and in groups of 4 rows
(s08's two orders). Counted, never timed."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s08_grouped import grouped, row_major  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def panels(order, wave, **kw):
    tiles = [order(p, 16, 16, **kw) for p in range(wave)]
    return len({m for m, _ in tiles}) + len({n for _, n in tiles})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "panels.csv", "w", encoding="utf8") as f:
        f.write("wave,row_major,grouped4,grouped8\n")
        for wave in (8, 16, 32, 48, 64, 96, 128):
            f.write(f"{wave},{panels(row_major, wave)},{panels(grouped, wave, group=4)},"
                    f"{panels(grouped, wave, group=8)}\n")


if __name__ == "__main__":
    main()
