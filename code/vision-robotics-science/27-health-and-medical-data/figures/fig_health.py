"""Figure data for chapter 27: AUC with 95 % intervals for four evaluations; reliability by
tenths of risk at sites A+B (held-out patients) and C; decision curves at site C."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import evaluate  # noqa: E402
import numpy as np  # noqa: E402
import records  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


ab = records.join(*(records.records(s, 3000, seed=0) for s in "AB"))
c = records.records("C", 3000, seed=0)
key = np.char.add(ab["site"], ab["patient"].astype(str))
visit = np.random.default_rng(0).random(len(key)) < 0.8
patient = evaluate.by_patient(ab)
rows = []
for name, train in (("by visit", visit), ("by patient", patient)):
    m = evaluate.model(ab, train)
    p, q = evaluate.risk(m, ab), evaluate.risk(m, c)
    rows.append([f"held out, {name}", *evaluate.auc_ci(ab["label"][~train], p[~train],
                                                       key[~train])])
m = evaluate.model(ab, patient)
q = evaluate.risk(m, c)
rows.append(["site C, records", *evaluate.auc_ci(c["label"], q, c["patient"])])
rows.append(["site C, illness", *evaluate.auc_ci(c["ill"], q, c["patient"])])
write("auc.csv", ["k", "evaluation", "auc", "low", "high"],
      [[k, n.replace(",", ""), f"{a:.4f}", f"{lo:.4f}", f"{hi:.4f}"]
       for k, (n, a, lo, hi) in enumerate(rows)])

p = evaluate.risk(m, ab)[~patient]
y = ab["label"][~patient]
for name, risk, truth in (("ab", p, y), ("c", q, c["label"])):
    edges = np.quantile(risk, np.linspace(0, 1, 11)[1:-1])
    bins = np.digitize(risk, edges)
    write(f"reliability_{name}.csv", ["predicted", "recorded"],
          [[f"{risk[bins == k].mean():.4f}", f"{truth[bins == k].mean():.4f}"]
           for k in range(10)])

local = np.zeros(len(q), bool)
local[np.random.default_rng(0).permutation(len(q))[:1000]] = True
logit = np.log(q / (1 - q)).reshape(-1, 1)
risk = LogisticRegression().fit(logit[local], c["label"][local]).predict_proba(logit)[:, 1]
yc, risk = c["label"][~local], risk[~local]
curve = []
for t in np.arange(0.005, 0.301, 0.005):
    gain = [(act & yc).mean() - (act & ~yc).mean() * t / (1 - t)
            for act in (risk >= t, np.ones(len(yc), bool))]
    curve.append([f"{t:.3f}", f"{gain[0]:.5f}", f"{gain[1]:.5f}"])
write("decision.csv", ["threshold", "model", "all"], curve)
