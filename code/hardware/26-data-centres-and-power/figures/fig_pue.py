"""Writes figdata/hardware/26-data-centres-and-power/pue.csv and averages.csv: Google's fleet PUE
by year, and the published industry and US averages. Published."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from published import GOOGLE_PUE_BY_YEAR, PUE  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/26-data-centres-and-power"
OUT.mkdir(parents=True, exist_ok=True)
lines = [f"{y},{p:.2f}" for y, p in sorted(GOOGLE_PUE_BY_YEAR.items())]
(OUT / "pue.csv").write_text("year,pue\n" + "\n".join(lines) + "\n", encoding="utf8")
avg = [f"2020,{PUE['US average, 2020']:.2f}", f"2025,{PUE['industry survey, 2025']:.2f}"]
(OUT / "averages.csv").write_text("year,pue\n" + "\n".join(avg) + "\n", encoding="utf8")
print(f"{len(lines)} years, {len(avg)} averages written")
