"""Chart data: nodes against depth for the three orderings, read from the step's output."""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
lines = (HERE / "outputs" / "s08_ordering.txt").read_text(encoding="utf8").splitlines()[2:]
with open(OUT / "nodes.csv", "w", encoding="utf8") as f:
    f.write("depth,left,centre,score\n")
    for line in lines:
        f.write(",".join(line.split()) + "\n")
