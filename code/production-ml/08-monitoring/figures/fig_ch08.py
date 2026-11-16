"""Chart data for chapter 8: daily orders against a fixed band and the weekday-aware one,
the daily and trailing-week block rate with the budget band, and each alert's precision
and detection delay on the incident month."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "exercises"))
import drift_monitor as M  # noqa: E402
from scipy.stats import norm  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
NEVER = 32  # where an alert that never caught the incident is drawn

w, X, score, t = M.shop()
d, wd = M.alerts(w, X, score, t)
v = d.orders
ref = v.loc[150:209]
shape = ref.groupby(wd).mean() / ref.mean()
expected = v.shift(1).rolling(7).mean() * wd.map(shape)
ratio = (v / expected).loc[157:209]
z_week = norm.ppf(1 - M.BUDGET / len(M.FINAL) / 2)
rate = M.weekly(d, "block_rate")
rref = rate.loc[156:209]
with (OUT / "daily.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["day", "orders", "monday", "fixed_lo", "fixed_hi", "exp_lo", "exp_hi",
                  "block_rate", "week_rate", "week_lo", "week_hi"])
    for day in range(180, 300):
        out.writerow([day, int(v[day]), int(wd[day] == 0),
                      f"{ref.mean() - 2 * ref.std():.1f}", f"{ref.mean() + 2 * ref.std():.1f}",
                      f"{expected[day] * (ratio.mean() - 2 * ratio.std()):.1f}",
                      f"{expected[day] * (ratio.mean() + 2 * ratio.std()):.1f}",
                      f"{d.block_rate[day]:.5f}", f"{rate[day]:.5f}",
                      f"{rref.mean() - z_week * rref.std():.5f}",
                      f"{rref.mean() + z_week * rref.std():.5f}"])

card = M.scorecard(d, M.fixed_band)
with (OUT / "alerts.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["alert", "pages", "precision", "delay", "caught"])
    for col, (n, _true, prec, delay) in card.iterrows():
        caught = delay.strip() != "-"
        name = col.replace("psi_", "PSI ").replace("_days", "").replace("_", " ")
        out.writerow([name, n, f"{prec:.3f}",
                      int(delay) if caught else NEVER, int(caught)])
