"""Write the chart data of ch. 6: each variant's score in each prompt format, and, for B and
A under the system prompt, how many items one parser passes and another fails."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from lab.harness import run  # noqa: E402
from variants import FORMATS, PARSERS, SUITE, VARIANTS, model  # noqa: E402

OUT = ROOT / "figdata/evaluation/06-eval-harnesses"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for y, name in enumerate(VARIANTS):
    m = model(name)
    scores = [run(SUITE.replace(format=f), m).score()["all"].estimate for f in FORMATS.values()]
    rows.append(f"{y},{name}," + ",".join(f"{s:.4f}" for s in scores))
(OUT / "formats.csv").write_text("y,variant," + ",".join(f.replace("-", "") for f in FORMATS)
                                 + "\n" + "\n".join(rows) + "\n", encoding="utf8")

system = SUITE.replace(format=FORMATS["system"])
for name in ("B", "A"):
    rows, m = [], model(name)
    passed = {p: run(system.replace(grader=g), m).per_item("passed") for p, g in PARSERS.items()}
    for i, row in enumerate(PARSERS):
        for j, col in enumerate(PARSERS):
            n = sum(passed[row][k] == 1.0 and passed[col][k] == 0.0 for k in passed[row])
            rows.append(f"{j},{i},{n}")
    (OUT / f"parsers_{name.lower()}.csv").write_text("x,y,count\n" + "\n".join(rows) + "\n",
                                                     encoding="utf8")
