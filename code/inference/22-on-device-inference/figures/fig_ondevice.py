"""Exact data for chapter 22's chart of loss against bytes: step 4's BASE and SMALL at six widths of weights, one
scale per row, on chapter 3's validation text."""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
st = runpy.run_path(str(HERE / "steps" / "s04_bits.py"), run_name="figure")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["tier,base,bits,kib,loss"]
    for tier, bits, size, loss in st["options"]():
        rows.append(f"{tier},{int(tier == 'base')},{bits},{size / 1024:.1f},{loss:.4f}")
    (OUT / "bits.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
