"""Q against what really followed, read from the captured output of s09."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
lines = (HERE / "outputs/s09_q_honest.txt").read_text().splitlines()[2:]
with (OUT / "q_honest.csv").open("w") as f:
    f.write("moves,q,actual,ret\n")
    for line in lines:
        f.write(",".join(line.split()) + "\n")
