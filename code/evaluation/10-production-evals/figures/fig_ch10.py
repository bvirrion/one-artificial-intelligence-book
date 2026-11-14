"""Write the chart data of ch. 10: the offline and traffic mixes by family; the review sample's
interval width per family (from s03's output); retry rate against error rate per family for
both versions."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from signals import outcomes  # noqa: E402
from traffic import FAMILIES, mix, week  # noqa: E402

OUT = ROOT / "figdata/evaluation/10-production-evals"
OUT.mkdir(parents=True, exist_ok=True)
rows = ["family,x,offline,monday,sunday"]
rows += [f"{f.replace('_', ' ')},{i},{1 / 6:.4f},{mix(0)[f]:.4f},{mix(6)[f]:.4f}"
         for i, f in enumerate(FAMILIES)]
(OUT / "mix.csv").write_text("\n".join(rows) + "\n")
text = (HERE / "outputs/s03_sample.txt").read_text()
found = re.findall(r"^(\w+) +[\d.]+ +([\d.]+) +([\d.]+)$", text, re.M)
(OUT / "width.csv").write_text("family,x,uniform,stratified\n" + "".join(
    f"{f.replace('_', ' ')},{i},{u},{s}\n" for i, (f, u, s) in enumerate(found)))
convs = week()
rows = ["version,family,wrong,retried"]
for v in ("A", "B"):
    out = outcomes(v, convs)
    for f in FAMILIES:
        mine = [o for c, o in zip(convs, out, strict=True) if c.family == f]
        rows.append(f"{v},{f.replace('_', ' ')},{sum(not r for r, _ in mine) / len(mine):.4f},"
                    f"{sum(a == 'retry' for _, a in mine) / len(mine):.4f}")
(OUT / "signals.csv").write_text("\n".join(rows) + "\n")
