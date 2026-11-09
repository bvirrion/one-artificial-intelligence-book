"""The return of every episode in the three logs, binned."""
import numpy as np
from common import load, write_rows

ns = load("s02_logs")
edges = np.array([0, 25, 50, 100, 200, 300, 400, 499, 501])
rows = {}
for name, (noise, seed) in ns["LOGS"].items():
    _, returns, _ = ns["make_log"](noise, seed)
    rows[name] = np.histogram(returns, edges)[0] / len(returns)
labels = ["0-24", "25-49", "50-99", "100-199", "200-299", "300-399", "400-499", "500"]
table = [[i, labels[i], *(rows[k][i] for k in rows)] for i in range(len(labels))]
write_rows("logs.csv", ["bin", "label", *rows], table)
print({k: np.round(v, 3).tolist() for k, v in rows.items()})
