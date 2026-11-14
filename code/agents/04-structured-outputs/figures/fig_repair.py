"""Data for chapter 4's chart, exact: the share of the 1,000 replies valid after 0 to 6 repair rounds, for the
stand-in writer fixing a reply with chance 0.3, 0.6 and 0.9 (s05's run())."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name
FIXES, ROUNDS = (0.3, 0.6, 0.9), 6


def main():
    sys.path.insert(0, str(HERE / "steps"))
    with redirect_stdout(io.StringIO()):
        s05 = runpy.run_path(str(HERE / "steps" / "s05_repair.py"), run_name="figure")
    done = {fix: s05["run"](fix, rounds=ROUNDS)[0] for fix in FIXES}
    rows = ["rounds," + ",".join(f"fix{int(fix * 10)}" for fix in FIXES)]
    for r in range(ROUNDS + 1):
        share = [sum(d is not None and d <= r for d in done[fix]) / len(done[fix]) for fix in FIXES]
        rows.append(f"{r}," + ",".join(f"{s:.3f}" for s in share))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "repair.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
