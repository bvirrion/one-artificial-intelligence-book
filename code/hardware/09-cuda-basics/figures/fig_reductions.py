"""Chapter 9's chart: the four block sums of the weekend problem counted on lab.gpusim (warp
instructions, shared-memory wavefronts, barriers, shuffles), for 4 blocks of 256 threads.
Counted, never timed."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))
from pb_reductions import counts  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = counts()
    with open(OUT / "reductions.csv", "w", encoding="utf8") as f:
        f.write("x,name,warp_instructions,shared_wavefronts,barriers,shuffles\n")
        for x, (name, c) in enumerate(rows.items()):
            f.write(f"{x},{name},{c.warp_instructions},{c.shared_wavefronts},{c.barriers},"
                    f"{c.shuffles}\n")


if __name__ == "__main__":
    main()
