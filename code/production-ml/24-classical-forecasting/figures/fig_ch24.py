"""Chart data for chapter 24: store 0's last eight weeks before day 704 with the
seasonal naive and Holt-Winters forecasts made at day 690 (recomputed with the
parameters s05 prints), and MASE by horizon with 95 % half-widths for four methods
(read from s12's output)."""
import csv
import re
from pathlib import Path

import numpy as np
from lab import forecasting, shopworld

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
ORIGIN, H = 690, 14


def text(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = shopworld.demand_panel(seed=0)
    y = panel.groupby(["store", "day"]).units.sum().unstack().to_numpy(float)
    a, b, g = (float(v) for v in re.search(
        r"Holt-Winters: alpha ([\d.]+), beta ([\d.]+), gamma ([\d.]+)",
        text("s05_hw")).groups())
    hist = y[:, :ORIGIN]
    sn, hw = forecasting.seasonal_naive(hist, H), forecasting.holt_winters(hist, H, a, b, g)
    days = range(ORIGIN - 42, ORIGIN + H)
    write("store0.csv", ["day", "actual", "snaive", "hw"],
          [[d, int(y[0, d]), f"{sn[0, d - ORIGIN]:.1f}" if d >= ORIGIN else "nan",
            f"{hw[0, d - ORIGIN]:.1f}" if d >= ORIGIN else "nan"] for d in days])
    blocks = re.findall(r"^(.+) \(all days ([\d.]+)\)\n  (.+)\n  (.+)$", text("s12_league"),
                        re.M)
    keep = {"seasonal naive": "snaive", "mean of the last 28 days": "ma",
            "Holt-Winters": "hw", "gradient boosting": "gb"}
    cols = {keep[n]: (m.split(), h.split()) for n, _, m, h in blocks if n in keep}
    header = ["h"] + [f"{k}{s}" for k in keep.values() for s in ("", "_half")]
    write("league.csv", header,
          [[k + 1] + [v for c in keep.values() for v in (cols[c][0][k], cols[c][1][k])]
           for k in range(H)])
    assert np.isclose(np.abs(hw - y[:, ORIGIN:ORIGIN + H]).mean(), 61.2, atol=0.05)


if __name__ == "__main__":
    main()
