"""Writes figdata/hardware/24-performance-modelling/validate.csv: for each timed shape, the
measured step (s03, s04), s02's roofline at peak, and the model s04 fitted, in the column
fitted or held, the other nan. Measured on the laptop; reads captured outputs only."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from fitted import fitted  # noqa: E402
from lab.perfmodel import gpt_ops  # noqa: E402
from laptop import laptop, shape  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/24-performance-modelling"
OUT.mkdir(parents=True, exist_ok=True)
rows = []
for stem, kind in (("s03_validate_here", "fitted"), ("s04_fitted_on_test", "held out")):
    text = (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")
    for s, m in re.findall(r"^(\d+ \d+ \d+ \d+ \d+) +[\d.]+ ms +([\d.]+) ms", text, re.M):
        ops = gpt_ops(*shape(*map(int, s.split())))
        model = f"{fitted().compute_time(ops) * 1e3:.2f}"
        fit, held = (model, "nan") if kind == "fitted" else ("nan", model)
        rows.append(f"{m},{laptop().compute_time(ops) * 1e3:.2f},{fit},{held}")
header = "measured,peak,fitted,held\n"  # the model's prediction in the column of its kind
(OUT / "validate.csv").write_text(header + "\n".join(rows) + "\n", encoding="utf8")
print(f"{len(rows)} shapes written")
