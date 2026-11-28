"""Writes figdata/hardware/23-linux-for-accelerators/huge.csv from s04's captured output: per
working set, the time per read on each page size and how many times faster the huge pages
are, with its interval. Measured on the laptop; this script only reads."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/23-linux-for-accelerators"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s04_huge.txt").read_text(encoding="utf8")
rows = re.findall(r"^ +(\d+) MiB +([\d.]+) +([\d.]+) +([\d.]+) \[([\d.]+), ([\d.]+)\]", text,
                  flags=re.M)
lines = [f"{mib},{small},{huge},{r},{float(r) - float(lo):.2f},{float(hi) - float(r):.2f}"
         for mib, small, huge, r, lo, hi in rows]
header = "mib,small,huge,ratio,minus,plus\n"
(OUT / "huge.csv").write_text(header + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} working sets written")
