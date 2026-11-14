"""Write the chart data of ch. 8: every score of the three versions on the four suites with its
interval, and the cold and warm run times per suite, read from the captured s09 output."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
import evalkit as kit  # noqa: E402

OUT = ROOT / "figdata/evaluation/08-project-an-eval-harness"
OUT.mkdir(parents=True, exist_ok=True)
results = kit.evaluate()
rows = ["suite,x,v,version,score,low,high"]
for i, s in enumerate(kit.SUITES):
    for j, v in enumerate(kit.VERSIONS):
        iv = results[v, s].score()["all"]
        x = i + 0.25 * (j - 1)
        rows.append(f"{s},{x:.2f},{j},{v},{iv.estimate:.4f},{iv.low:.4f},{iv.high:.4f}")
(OUT / "scores.csv").write_text("\n".join(rows) + "\n")
timing = ["suite,x,cold,warm"]
text = (HERE / "outputs/s09_timing.txt").read_text()
for i, s in enumerate(kit.SUITES):
    cold, warm = re.search(rf"^{s} +cold +([\d.]+) s +warm +([\d.]+) s", text, re.M).groups()
    timing.append(f"{s},{i},{cold},{warm}")
(OUT / "timing.csv").write_text("\n".join(timing) + "\n")
