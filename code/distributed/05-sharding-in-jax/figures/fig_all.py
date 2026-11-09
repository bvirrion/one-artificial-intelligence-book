"""Write the chart of bytes per device against P: counted from the programs XLA compiles at P = 4, 16, 64 and 256."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def main() -> None:
    spec = importlib.util.spec_from_file_location("square_root", HERE / "exercises" / "square_root.py")
    square_root = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(square_root)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["P,one_d,two_d"]
    for p in (4, 16, 64, 256):
        p, _, one, two, _ = square_root.count(p)
        rows.append(f"{p},{one},{two}")
    (OUT / "square_root.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
