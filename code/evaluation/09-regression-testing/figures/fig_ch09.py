"""Write the chart data of ch. 9: family and slice scores of the released version and the
candidate; false alarms and detections by tolerance (from s07's output); detection by slice
size for planted drops (from s09's output)."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from gate import family_scores, golden, model, released, slices  # noqa: E402
from lab import harness as h  # noqa: E402

OUT = ROOT / "figdata/evaluation/09-regression-testing"
OUT.mkdir(parents=True, exist_ok=True)
rows = ["name,kind,released,candidate"]
old, new = (family_scores(h.run(golden(), m)) for m in (released(), model("candidate")))
rows += [f"{f},0,{old[f]:.4f},{new[f]:.4f}" for f in old]
for k, s in slices().items():
    a, b = (h.run(s, model(v)).score()["all"].estimate for v in ("B", "candidate"))
    rows.append(f"{k.replace(',', '')},1,{a:.4f},{b:.4f}")
(OUT / "scores.csv").write_text("\n".join(rows) + "\n")
text = (HERE / "outputs/s07_tolerance.txt").read_text()
tol = re.findall(r"^ +(0\.\d\d) +(\d\.\d+) +(\d\.\d+)$", text, re.M)
(OUT / "tolerance.csv").write_text("tolerance,alarms,caught\n" + "".join(f"{a},{b},{c}\n" for a, b, c in tol))
text = (HERE / "outputs/s09_plant.txt").read_text()
size = re.findall(r"^ +(\d+) +([\d.]+) +([\d.]+) +([\d.]+)$", text, re.M)
(OUT / "detection.csv").write_text("n,d05,d10,d20\n" + "".join(",".join(r) + "\n" for r in size))
