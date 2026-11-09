"""Exact data for chapter 18's charts, from the steps' simulators: attempts and answers a second around the stall
(s05 with retries, s07 with a retry budget), each worker's p99 with one bad machine (s09), and the hourly burn rate
over the month of s12."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def step(name):
    with redirect_stdout(io.StringIO()):  # s12 prints as it runs
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sent, good, _ = step("s05_metastable.py")["simulate"]()
    bsent, bgood, _ = step("s07_budget.py")["simulate"](budget=0.1)
    rows = ["t,retry_sent,retry_good,budget_sent,budget_good"]
    rows += [f"{t},{sent[t]:.0f},{good[t]:.0f},{bsent[t]:.0f},{bgood[t]:.0f}" for t in range(40, 181)]
    (OUT / "stall.csv").write_text("\n".join(rows) + "\n")
    s09 = step("s09_bad_machine.py")
    rows = ["worker,plain_p99,ejected_p99"]
    with redirect_stdout(io.StringIO()):
        runs = [s09["simulate"](), s09["simulate"](eject=True)]
    for w in range(s09["WORKERS"]):
        p99 = [np.percentile([v[0] for v in got.values() if v[1] == w], 99) * 1000 for got in runs]
        rows.append(f"{w},{p99[0]:.0f},{p99[1]:.0f}")
    (OUT / "workers.csv").write_text("\n".join(rows) + "\n")
    s12 = step("s12_burn_alert.py")
    hourly = s12["burn"](60)[59::60]
    rows = ["day,burn1h"] + [f"{(h + 1) / 24:.4f},{b:.3f}" for h, b in enumerate(hourly)]
    (OUT / "burn.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
