"""Writes figdata/hardware/19-inside-an-ml-framework/cost.csv from s03's captured output: the
microseconds of one add at each size under each mode, and each mode's fitted a + b n.
Reads the measured output; times nothing itself."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/19-inside-an-ml-framework"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s03_cost.txt").read_text(encoding="utf8")
rows = re.findall(r"^ *([\d,]+) +([\d.]+) +([\d.]+) +([\d.]+)$", text, flags=re.M)
fits = {m: (float(a), float(b)) for m, a, b in
        re.findall(r"^(\S+(?: on)?) +a = +([\d.]+) us, b = ([\d.]+) ns", text, flags=re.M)}
lines = []
for n, *t in rows:
    n = int(n.replace(",", ""))
    model = [a + b * n / 1000 for a, b in fits.values()]
    lines.append(",".join([str(n), *t, *(f"{v:.3f}" for v in model)]))
header = "n,grad,nograd,inference,fitgrad,fitnograd,fitinference"
(OUT / "cost.csv").write_text(header + "\n" + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} sizes, {len(fits)} fits written")
