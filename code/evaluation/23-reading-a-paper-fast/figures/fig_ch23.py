"""Write the chart data of ch. 23: the digits bars of the fictional paper's figure, as printed
and redrawn (s06); and each row's gain against the half-width of its own interval (s03)."""
import math
import sys
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/23-reading-a-paper-fast"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from paper import FIGURE, TABLE  # noqa: E402
from paperchecks import gain  # noqa: E402

_, n, m1, s1, m2, s2 = TABLE[FIGURE["task"]]
t = stats.t.ppf(0.975, n - 1)
rows = [f"{x},{name},{m:.2f},{100 - m:.2f},{t * s / math.sqrt(n):.3f}\n"
        for x, (name, m, s) in enumerate((("baseline", m1, s1), ("ours", m2, s2)))]
(OUT / "bars.csv").write_text("x,row,accuracy,error,half\n" + "".join(rows))

ANCHOR = {"digits": "west", "wine": "west", "addition": "east"}  # label side, clear of the frame
rows = []
for task, (_, n, m1, s1, m2, s2) in TABLE.items():
    est, low, high = gain(m1, s1, m2, s2, n)
    rows.append(f"{task},{est:.3f},{(high - low) / 2:.3f},{ANCHOR[task]}\n")
(OUT / "gains.csv").write_text("task,gain,half,anchor\n" + "".join(rows))
