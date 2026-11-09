"""Chart data: held-out loss against the peak learning rate, two seeds (s03); paired against unpaired differences
(s08); and the learning rate of four schedules of s05 over the run, computed from the same formulas.

It reads outputs/s03_peak.txt and s08_paired.txt, so it reruns no training.
"""
import math
from pathlib import Path

from lab.schedules import warmup_cosine

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


def cosine_by_hand(step, total, warmup, lr):
    """As in s05: no clamp at the end."""
    if step < warmup:
        return lr * (step + 1) / warmup
    return 0.5 * lr * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "peak.csv", "w", encoding="utf8") as f:
        f.write("lr,seed1,seed2,mean\n")
        for line in lines("s03_peak")[3:]:
            f.write(",".join(line.split()) + "\n")
    with open(OUT / "paired.csv", "w", encoding="utf8") as f:
        f.write("seed,paired,unpaired\n")
        for line in lines("s08_paired")[2:6]:
            v = line.split()
            f.write(f"{v[0]},{float(v[3])},{float(v[6])}\n")
    peak = 1.0  # rates as a fraction of the peak
    with open(OUT / "schedules.csv", "w", encoding="utf8") as f:
        f.write("step,fits,long,floor,hand\n")
        for t in range(0, 2000, 20):
            f.write(f"{t},{warmup_cosine(t, 2000, 100, peak):.4f},{warmup_cosine(t, 8000, 100, peak):.4f},"
                    f"{warmup_cosine(t, 2000, 100, peak, min_lr=peak / 10):.4f},"
                    f"{cosine_by_hand(t, 1000, 100, peak):.4f}\n")
    print("wrote", sorted(p.name for p in OUT.glob("*.csv")))
