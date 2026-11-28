"""Chapter 8's model chart: the host and device rows of s11's queue model for the first 10
kernels and the sync, in the compute-bound and the launch-bound regimes. Counted, not
measured."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from devicequeue import Queue  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for regime, kernel_us in (("compute", 50.0), ("launch", 2.0)):
        q = Queue(launch_us=5.0)
        for i in range(10):
            q.launch(f"k{i}", kernel_us)
        q.sync("loss.item()")
        rows = {"launch": [], "sync": [], "kernel": []}
        for start, end, label in q.host_rows:
            rows["sync" if label == "loss.item()" else "launch"].append((1, start, end - start))
        for start, end, _ in q.device_rows:
            rows["kernel"].append((0, start, end - start))
        for kind, found in rows.items():
            with open(OUT / f"queue_{regime}_{kind}.csv", "w", encoding="utf8") as f:
                f.write("row,start,dur\n")
                for row, start, dur in found:
                    f.write(f"{row},{start},{dur}\n")

if __name__ == "__main__":
    main()
