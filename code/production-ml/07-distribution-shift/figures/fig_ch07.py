"""Chart data for chapter 7: per-feature KS statistic and PSI under each scenario; BBSE's weekly fraud rate against
the true one in a shop with a fraud wave from day 240 and a concept shift from day 300."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "exercises"))
import numpy as np  # noqa: E402
import shift as S  # noqa: E402
from lab.driftdetect import bbse, confusion, feature_tests, psi  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
FLOOR = 1e-5  # the log axis' floor: a PSI of 0 is drawn there

names = list(S.SCENARIOS)
now = {name: S.after(knobs)[0] for name, knobs in S.SCENARIOS.items()}
tests = {name: feature_tests(S.X[S.ref], Xs) for name, Xs in now.items()}
with (OUT / "ks_psi.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["code", "feature"] + [f"ks_{n}" for n in names] + [f"psi_{n}" for n in names])
    for code, feat in enumerate(S.X.columns):
        ks = [f"{tests[n].statistic[feat]:.4f}" for n in names]
        ps = [f"{max(psi(S.X[S.ref][feat], now[n][feat]), FLOOR):.5f}" for n in names]
        out.writerow([code, feat.replace("_", " ")] + ks + ps)

C = confusion(S.p_ref >= S.threshold, S.y[S.ref])
w = S.world({"label": (240, 3.0), "concept": (300, 1.0)}).orders
days, fraud = w.day.to_numpy(), w.is_fraud.to_numpy()
block = S.scores(S.features(w)) >= S.threshold
with (OUT / "bbse_weekly.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["week_start", "mid", "true_rate", "bbse_rate", "block_rate"])
    for start in range(150, 361, 7):
        rows = (days >= start) & (days < start + 7)
        est = bbse(C, block[rows])["prior_cur"][1]
        out.writerow([start, start + 3.5, f"{fraud[rows].mean():.5f}", f"{est:.5f}", f"{np.mean(block[rows]):.5f}"])
