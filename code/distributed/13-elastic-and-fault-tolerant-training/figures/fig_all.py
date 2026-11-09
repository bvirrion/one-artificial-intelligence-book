"""Write the chart data: hours lost a month against the watchdog's limit (captured s08, a seeded simulation), and the
minutes before a person is paged against the restart budget, for a poison batch (the mean of lab.supervise's waits)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
REACH = 120.0  # seconds from a launch to the poison batch: start, load the checkpoint, train to the bad step


def paged_after(budget, base, cap, jitter):
    """Seconds from the first failure to the page: every retry's mean wait, and every retry's run to the poison."""
    waits = [min(cap, base * 2**a) * (1 - jitter / 2) for a in range(budget)]  # RestartPolicy's wait, on average
    return sum(waits) + budget * REACH


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = (HERE / "outputs" / "s08_delay.txt").read_text(encoding="utf8")
    rows = ["limit,alarms,lost"] + [f"{lim},{a.replace(',', '')},{lost}" for lim, a, lost in
                                     re.findall(r"^\s+(\d+)s\s+([\d,]+)\s+\S+s\s+(\S+)$", text, re.M)]
    (OUT / "delay.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    rows = ["budget,none,fixed,backoff"]
    for k in range(1, 11):
        rows.append(f"{k},{paged_after(k, 0, 0, 0) / 60:.2f},{paged_after(k, 60, 60, 0) / 60:.2f},"
                    f"{paged_after(k, 10, 600, 1.0) / 60:.2f}")
    (OUT / "budget.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
