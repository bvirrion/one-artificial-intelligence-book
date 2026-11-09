"""Chart data: each variant's mean loss, with its seed range, against the cache it keeps for a sequence of 64 tokens."""
import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name

VARIANTS = ((0, "4 heads", 4, None, "south east"), (0, "2 groups", 2, None, "south"),
            (0, "1 group", 1, None, "south west"), (1, "window 4", 4, 4, "west"),
            (1, "window 8", 4, 8, "west"), (1, "window 16", 4, 16, "north west"))


def main() -> None:
    sys.path.insert(0, str(HERE / "exercises"))
    from attn import CFG, run

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "tradeoff.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "label", "bytes", "mean", "low", "high", "anchor"])
        for kind, label, groups, window, anchor in VARIANTS:
            vals = [run(seed, groups=groups, window=window)["val"] for seed in (1, 2, 3)]
            mean = statistics.mean(vals)
            cached = 2 * CFG.layers * groups * CFG.head_d * 4 * min(window or CFG.block_size, CFG.block_size)
            writer.writerow([kind, label, cached, f"{mean:.4f}", f"{mean - min(vals):.4f}", f"{max(vals) - mean:.4f}",
                             anchor])


if __name__ == "__main__":
    main()
