"""Chart data: distinct windows read by a 3,000-batch job against the number of restarts, cursor kept and lost (s08).

It reads outputs/s08_preempt.txt, so it reruns nothing.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = (HERE / "outputs" / "s08_preempt.txt").read_text(encoding="utf8").splitlines()[3:]
    with open(OUT / "preempt.csv", "w", encoding="utf8") as f:
        f.write("pieces,restarts,kept,lost\n")
        for row in rows:
            v = row.replace(",", "").split()
            f.write(f"{int(v[0]) + 1},{v[0]},{v[1]},{v[2]}\n")
