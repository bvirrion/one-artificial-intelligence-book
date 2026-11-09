"""Measured data for chapter 15's chart of the knee: the mean wait in front of one PyEngine slot serving BASE, at
seven utilisations, on s02's traces, with mu from s02's calibration; each point also at the
utilisation the engine ran at, by its own service time. Not run by tools/figdata.sh: its digits depend
on the machine and on its load. About eight minutes."""
import os
import platform
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    src = (HERE / "steps" / "s02_knee.py").read_text(encoding="utf8")
    ns: dict = {"__name__": "bench"}
    exec(src[:src.index('\nprint("rho')], ns)  # loads BASE and calibrates: mu
    rows = []
    for rho in (0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9):
        trace = ns["trace"](rho * ns["mu"], 60, seed=int(rho * 100))
        records = ns["PyEngine"](ns["model"], 1, ns["Continuous"]()).run(trace)
        service = sum(r.done - r.start for r in records) / len(records)
        own = rho * ns["mu"] * service  # the utilisation the engine really ran at
        rows.append(f"{rho},{own:.4f},{1000 * service:.3f},{1000 * ns['mean_wait'](records):.3f}\n")
    (OUT / "measured_knee.csv").write_text("rho,own_rho,service_ms,engine_ms\n" + "".join(rows))
    (OUT / "measured_knee.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; "
        f"torch {torch.__version__}; mu {ns['mu']:.2f} requests a second\n")


if __name__ == "__main__":
    main()
