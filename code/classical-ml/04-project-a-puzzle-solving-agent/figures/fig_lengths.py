"""Chart data: optimal lengths over all 8-puzzle states; expansions against heuristic; the cost table."""
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
from s03_table import exact_distances  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
lengths = Counter(exact_distances().values())
with open(OUT / "lengths.csv", "w", encoding="utf8") as f:
    f.write("length,states\n")
    for length in sorted(lengths):
        f.write(f"{length},{lengths[length]}\n")
rows = (HERE / "outputs" / "s13_table.txt").read_text(encoding="utf8").splitlines()[2:]
with open(OUT / "costs.csv", "w", encoding="utf8") as f:
    f.write("puzzle,method,work,peak\n")
    for row in rows:
        fields = re.match(r"(\S+)\s+(.*?)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)", row).groups()
        f.write(f"{fields[0]},{fields[1].replace(' ', '_')},{fields[3]},{fields[4]}\n")
