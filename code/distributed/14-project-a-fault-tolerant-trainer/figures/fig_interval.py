"""Write the chapter's chart data: the overhead of each checkpoint interval, measured, first-order and exact."""
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
C, M, WORK, RUNS = 10, 500, 100_000, 20


def overhead(interval, seed):
    rng = random.Random(seed)
    clock, done, next_failure = 0, 0, rng.expovariate(1 / M)
    while done < WORK:
        segment = min(interval, WORK - done)
        if clock + segment + C > next_failure:
            clock = next_failure
            next_failure = clock + rng.expovariate(1 / M)
            continue
        clock += segment + C
        done += segment
    return clock / WORK - 1


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["interval,measured,first_order,exact"]
    for interval in (10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000):
        measured = sum(overhead(interval, s) for s in range(RUNS)) / RUNS
        exact = M * (math.exp((interval + C) / M) - 1) / interval - 1
        rows.append(f"{interval},{measured:.4f},{C / interval + interval / (2 * M):.4f},{exact:.4f}")
    (OUT / "overhead.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
