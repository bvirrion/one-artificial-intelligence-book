"""Chart data: attention scores per head and layer against clip length, joint and factorised (s09)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "cost.csv", "w", encoding="utf8") as f:
    f.write("frames,joint64,fact64,joint1024,fact1024\n")
    for F in (2, 4, 8, 16, 32, 64, 128, 256):
        cells = []
        for N in (64, 1024):
            cells += [(F * N) ** 2, F * N ** 2 + N * F ** 2]
        f.write(f"{F}," + ",".join(str(c) for c in cells) + "\n")
