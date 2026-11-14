"""Write the chart data of ch. 25: the simulated committees' share of accepted papers that a
second committee rejects, against reviewer noise, with the published points (s09); and one
result, digits right at widths 48 and 64, drawn badly and well from the results files (s04)."""
import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/25-writing-a-paper"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from evidence import flat  # noqa: E402
from review import two_committees  # noqa: E402
from scipy.stats import t  # noqa: E402

rows = ["share,rate227,rate25,random227,random25"]
for i in range(1, 20):
    f = i / 20
    a, b = (two_committees(f, rate=r)["rejected by the other"] for r in (0.227, 0.25))
    rows.append(f"{f:.2f},{a:.4f},{b:.4f},{1 - 0.227:.4f},{1 - 0.25:.4f}")
(OUT / "committee.csv").write_text("\n".join(rows) + "\n")
# the published points, placed at the subjective share the simulation fits (s09)
(OUT / "published.csv").write_text("share,other,label,anchor\n0.72,0.495,2014,north west\n"
                                   "0.71,0.506,2021,south east\n")

values = flat()
rows = ["width,x,mean,low,high,s1,s2,s3"]
for x, d in enumerate((48, 64)):
    ys = [values[f"runs/w{d}-s{s}/digits"] for s in (1, 2, 3)]
    half = t.ppf(0.975, 2) * stdev(ys) / 3**0.5
    rows.append(f"{d},{x},{mean(ys):.4f},{mean(ys) - half:.4f},{mean(ys) + half:.4f},"
                + ",".join(f"{y:.4f}" for y in ys))
(OUT / "drawn.csv").write_text("\n".join(rows) + "\n")
