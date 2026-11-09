"""Write the chart data: the stall of a save against world (captured s10, laptop, injected 2 MB/s disk), and the
tear probability of a save against the number of machines (the weekend problem's formula and simulation)."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
sys.path.insert(0, str(HERE / "exercises"))
from tear import simulate, tear  # noqa: E402


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = (HERE / "outputs" / "s10_snapshot.txt").read_text(encoding="utf8")
    rows = ["world,bytes,sync,snapshot"] + [f"{w},{b.replace(',', '')},{s},{c}" for w, b, s, c in
                        re.findall(r"^\s+(\d+)\s+([\d,]+)\s+(\S+)\s+(\S+)$", text, re.M)]
    (OUT / "stall.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    rows = ["n,formula"] + [f"{n},{tear(n):.6f}" for n in [int(round(10 ** (2 + k / 8))) for k in range(25)]]
    (OUT / "tear.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    rows = ["n,simulated"] + [f"{n},{simulate(n, 20_000):.6f}" for n in (1_000, 4_000, 16_000, 64_000)]
    (OUT / "tear_sim.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
