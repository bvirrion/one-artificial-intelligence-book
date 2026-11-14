"""Exact data for chapter 6's chart: every estimate of Epoch AI's table from 2018 with its
release kind, and the running records of open-weight and other models."""
import contextlib
import io
import runpy
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "industry" / HERE.name
END = date(2026, 11, 13)


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def calendar(d):
    return 1 + (d.toordinal() - 1) / 365.2425


def records(rows):
    out, best = [], 0.0
    for r in rows:
        if r["flop"] > best:
            best = r["flop"]
            out.append((calendar(r["day"]), best))
    out.append((calendar(END), best))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = step("s06_gap.py")["rows"]
    lines = ["t,flop,open"] + [f"{calendar(r['day']):.4f},{r['flop']:.4g},{int(r['open'])}"
                              for r in rows]
    (OUT / "points.csv").write_text("\n".join(lines) + "\n")
    for kind, keep in (("open", True), ("closed", False)):
        rec = records([r for r in rows if r["open"] == keep])
        lines = ["t,flop"] + [f"{t:.4f},{f:.4g}" for t, f in rec]
        (OUT / f"{kind}_records.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
