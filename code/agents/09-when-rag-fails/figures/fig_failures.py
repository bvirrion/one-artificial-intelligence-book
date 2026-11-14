"""Data for chapter 9's failure chart, measured: each failure's rate with its 95 % Wilson
interval, from s10's five eval sets."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name


def main():
    sys.path.insert(0, str(HERE / "steps"))
    from lab.evalstats import mean_ci

    with redirect_stdout(io.StringIO()):
        s10 = runpy.run_path(str(HERE / "steps" / "s10_taxonomy.py"), run_name="figure")
    rows = ["y,name,rate,low,high,n"]
    for y, (name, flags) in enumerate(reversed(list(s10["failures"].items())), start=1):
        iv = mean_ci([float(x) for x in flags], method="wilson")
        label = name.replace(",", "").replace(":", "")
        rows.append(f"{y},{label},{iv.estimate:.3f},{iv.low:.3f},{iv.high:.3f},{len(flags)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "failures.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
