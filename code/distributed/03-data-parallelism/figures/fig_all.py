"""Write the chapter's chart data. Measured charts read the captured outputs, so that they show the printed numbers."""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = (HERE / "outputs" / "s05_against_one.txt").read_text(encoding="utf8").splitlines()
    rows = [line.split() for line in lines[2:] if line.split()]
    csv = ["step,two,four"] + [f"{step},{two},{four}" for step, _, two, four in rows]
    (OUT / "against_one.csv").write_text("\n".join(csv) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
