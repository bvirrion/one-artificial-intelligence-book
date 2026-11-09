"""Write the chart data: the half-placed gang's chance against load (exact, from exercises/deadlock.py), and the
start time of a gang against its size (from the captured output of s11)."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
sys.path.insert(0, str(HERE / "exercises"))
from deadlock import exact  # noqa: E402


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["load,g4,g8"]
    for k in range(4, 17):  # 4 to 16 jobs on 16 slots (g=4) and on 32 slots (g=8): the same loads
        rows.append(f"{k / 4:.2f},{exact(k, 4, 16):.4f},{exact(k, 8, 32):.4f}")
    (OUT / "deadlock.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    text = (HERE / "outputs" / "s11_startup.txt").read_text(encoding="utf8")
    found = re.findall(r"^\s+(\d+)\s+(\d+)s\s+(\d+)s$", text, re.M)
    (OUT / "startup.csv").write_text("pods,median,p99\n" + "".join(f"{a},{b},{c}\n" for a, b, c in found),
                                     encoding="utf8")


if __name__ == "__main__":
    main()
