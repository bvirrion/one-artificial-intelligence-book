"""Write the chart data of ch. 15: the matrix of 12 checkpoints by 41 suites as the naive
runner left it (s03's killed worker) with the broken suite of s07 as row 40; and the eval
share of training against the cadence (s10)."""
import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/15-eval-infrastructure-at-scale"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from graders import checks_suite  # noqa: E402
from jobs import all_jobs, append, evaluate  # noqa: E402
from matrix import suites  # noqa: E402

cells = suites() + [checks_suite()]
jobs = all_jobs() + [(c, 40, k) for c in range(12) for k in range(2)]
with tempfile.TemporaryDirectory() as folder:
    evaluate(folder, jobs, append, die=(8, 28, 1), wait=10.0, cells=cells)
    rows = [json.loads(line) for line in open(f"{folder}/results.jsonl")]
names = [s.name for s in cells]
score = defaultdict(list)
for r in rows:
    score[r["ckpt"], names.index(r["suite"])].append(r["score"])
(OUT / "heatmap.csv").write_text("x,y,score\n" + "".join(
    f"{c},{s},{sum(score[c, s]) / len(score[c, s]):.3f}\n" for s in range(41) for c in range(12)))

text = (HERE / "outputs/s10_cost.txt").read_text()
rows = re.findall(r"^ +(\d+) +(\d+)% +(\d+)%$", text, re.M)
(OUT / "cadence.csv").write_text("k,delay,full,cheap\n" + "".join(
    f"{k},{int(k) - 1},{int(a) / 100:.2f},{int(b) / 100:.2f}\n" for k, a, b in rows))
