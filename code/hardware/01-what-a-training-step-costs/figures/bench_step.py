"""Measured data for chapter 1's charts, the median of five runs of each step: the share of time and of FLOPs by class
(s06), and the time of a step by batch size (s09). Run from the repository's root with the pinned environment."""
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "hardware" / HERE.name


def output(step):
    return subprocess.run([sys.executable, f"steps/{step}"], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout.splitlines()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    time_share, flop_share, ms = {}, {}, {}
    for _ in range(5):
        for line in output("s06_flops.py")[1:-1]:
            name, rest = line[:31].strip(), line[31:].split()
            time_share.setdefault(name, []).append(float(rest[2].rstrip("%")))
            flop_share.setdefault(name, []).append(float(rest[4].rstrip("%")))
        for line in output("s09_sweep.py")[:-2]:
            b = int(line.split()[0].removeprefix("B=") or line.split()[1])
            ms.setdefault(b, []).append(float(line.split("ms a step")[0].split()[-1]))
    with open(OUT / "measured_share.csv", "w", encoding="utf8") as f:
        f.write("class,time,flops\n")
        for name in sorted(time_share, key=lambda n: -statistics.median(time_share[n])):
            f.write(f"{name.replace(',', '')},{statistics.median(time_share[name]):.1f},"
                    f"{statistics.median(flop_share[name]):.1f}\n")
    with open(OUT / "measured_batch.csv", "w", encoding="utf8") as f:
        f.write("B,ms,us_token\n")
        for b, v in sorted(ms.items()):
            m = statistics.median(v)
            f.write(f"{b},{m:.2f},{m / (64 * b) * 1e3:.2f}\n")
    (OUT / "measured.meta").write_text("laptop, Core Ultra 7 155H, one thread, median of five runs\n", encoding="utf8")


if __name__ == "__main__":
    main()
