"""Data for chapter 9's abstention chart, measured: on s09's 400 answerable and 400
unanswerable questions, the share answered and the share of answers right, as the margin
threshold moves from 0 to 6 in steps of 0.25."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name


def main():
    sys.path.insert(0, str(HERE / "steps"))
    with redirect_stdout(io.StringIO()):
        s09 = runpy.run_path(str(HERE / "steps" / "s09_abstain.py"), run_name="figure")
    margin, right = s09["margin"], s09["right"]
    rows = ["threshold,answered,right"]
    for k in range(25):
        keep = margin >= 0.25 * k
        acc = right[keep].mean() if keep.any() else float("nan")
        rows.append(f"{0.25 * k:.2f},{keep.mean():.3f},{acc:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "abstain.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
