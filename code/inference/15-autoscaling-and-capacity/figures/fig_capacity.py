"""Data for chapter 15's exact charts: the generated fortnight's hourly demand (s01); the M/M/1 mean wait against
utilisation by formula and by the simulator with chapter 9's laptop constants (s02's trace); the share of late requests
against the scale-up lag in the fleet simulator (s08's spike); and one fresh weekday's demand, in workers, with the
fleet that s13's plan and the reactive rule give it. Run by tools/figdata.sh; exact. About two minutes."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def step(name, stop):
    """A step's definitions, up to the line that starts its printing; no model is loaded."""
    src = (HERE / "steps" / name).read_text(encoding="utf8").replace("model, _ = base_model()", "model = None")
    ns: dict = {"__name__": "figure"}
    exec(src[:src.index(stop)], ns)
    return ns


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s01 = step("s01_day.py", "\n\nrate = demand()")
    hourly = s01["demand"]().reshape(-1, 60).mean(axis=1)
    (OUT / "demand.csv").write_text("hour,rate\n" + "".join(f"{h},{r:.3f}\n" for h, r in enumerate(hourly)))

    from lab.servesim import Continuous, Cost, simulate
    s02 = step("s02_knee.py", "\n\n# Calibration")
    laptop = Cost(1.391e-3, 0.2018e-3, 0.0, 0.0743e-3)  # chapter 9's fit
    first, each = laptop.prefill(s02["PROMPT"]), laptop.step(1)
    outputs = [r.output for r in s02["trace"](10, 5000)]
    mu = 1 / (first + each * (sum(outputs) / len(outputs) - 1))
    rows = []
    for rho in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93):
        sim = s02["mean_wait"](simulate(s02["trace"](rho * mu, 3000, seed=7), Continuous(), laptop, 1))
        rows.append(f"{rho},{1000 * rho / (mu - rho * mu):.3f},{1000 * sim:.3f}\n")
    (OUT / "knee.csv").write_text("rho,formula_ms,sim_ms\n" + "".join(rows))

    s08 = step("s08_lag.py", '\n\nprint("lag (min)')
    during = np.array([600 <= r.t < 1200 for r in s08["SPIKE"]])
    rows = []
    for lag in (0, 30, 60, 120, 180, 300, 600, 900):
        late, paid = s08["measure"](s08["QueueScaler"](lag=lag))
        rows.append(f"{lag / 60:g},{100 * late[during].mean():.2f},{100 * late.mean():.2f},{paid:.3f}\n")
    (OUT / "lag.csv").write_text("lag_min,late_spike,late_all,hours\n" + "".join(rows))

    s13 = step("s13_plan.py", "\n\noptions = ")
    rate = s13["fresh"][0]
    day = slice(8 * s13["DAY"], 9 * s13["DAY"])  # a Tuesday of the second week
    planned = s13["serving"](s13["seasonal"](rate, 0.8, s13["SLOW"]), s13["SLOW"])
    reactive = s13["serving"](s13["reactive"](rate, 0.8), s13["SLOW"])
    need = rate / s13["CAPACITY"]
    rows = [f"{m / 60:.3f},{need[day][m]:.3f},{planned[day][m]:.0f},{reactive[day][m]:.0f}\n"
            for m in range(0, s13["DAY"], 5)]
    (OUT / "day.csv").write_text("hour,need,planned,reactive\n" + "".join(rows))


if __name__ == "__main__":
    main()
