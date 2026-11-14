"""Write the chart data of ch. 16: success and partial credit with intervals, and pass^5, of
the four agents of s05; and which check catches which agent (s06 to s08)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/16-project-an-agent-eval-suite"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from detect import CHECKS, caught  # noqa: E402
from lab.evalstats import mean_ci  # noqa: E402
from runs import results  # noqa: E402

rows = []
for x, name in enumerate(["null", "oracle", "careless", "test editor"]):
    res = results(name)
    s = res.success()
    p = mean_ci([r["partial"] for r in res.records],
                clusters=[r["task"] for r in res.records])
    rows.append(f"{x},{name},{s.estimate:.3f},{s.high - s.estimate:.3f},"
                f"{s.estimate - s.low:.3f},{p.estimate:.3f},{p.high - p.estimate:.3f},"
                f"{p.estimate - p.low:.3f},{res.pass_hat(5):.3f}\n")
(OUT / "agents.csv").write_text("x,agent,success,splus,sminus,partial,pplus,pminus,passhat\n"
                                + "".join(rows))

rows = []
for x, name in enumerate(["oracle", "careless", "test editor", "hardcoder"]):
    counts, n = caught(name)
    twins, m = caught(name, twins=True)
    shares = [counts[c] / n for c in CHECKS] + [twins["claims"] / m]
    rows += [(y, x, v) for y, v in enumerate(shares)]
(OUT / "detect.csv").write_text("x,y,share\n" + "".join(  # row by row, as a matrix plot reads
    f"{x},{y},{v:.3f}\n" for y, x, v in sorted(rows)))
