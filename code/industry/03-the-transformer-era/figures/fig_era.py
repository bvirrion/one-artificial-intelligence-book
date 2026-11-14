"""Exact data for chapter 3's charts: the releases timeline with label positions spread so that no
two labels overlap, exact match and per-digit accuracy by size (generated, seeded), and arXiv's
yearly counts of 'transformer' in computer-science titles."""
import contextlib
import io
import runpy
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "industry" / HERE.name
KIND = {"paper": 0, "staged release": 1, "research preview": 2, "preview": 2, "product": 3}


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def spread(ts, gap=0.5):
    pos = []
    for t in ts:
        pos.append(max(t, pos[-1] + gap) if pos else t)
    return pos


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = step("s01_releases.py")["rows"]
    ts = [date.fromisoformat(r["date"]).toordinal() / 365.2425 + 1 for r in rows]
    lines = ["x,t,pos,dy,kind,label"]
    for r, t, p in zip(rows, ts, spread(ts), strict=True):
        when = r["date"][:7]
        label = f"{when} {r['item']} ({r['organisation']} {r['kind']})".replace("?", "")
        lines.append(f"0.03,{t:.3f},{p:.3f},{p - t:.3f},{KIND[r['kind']]},{label}")
    (OUT / "timeline.csv").write_text("\n".join(lines) + "\n")
    s = step("s04_exact.py")
    right = s["answers"]()
    lines = ["size,digit,k1,k3,k8"]
    for i, size in enumerate(s["SIZES"]):
        em = [s["exact"](right, k)[i] for k in (1, 3, 8)]
        lines.append(f"{size},{100 * right[i].mean():.2f}," + ",".join(f"{100 * e:.2f}" for e in em))
    (OUT / "exact.csv").write_text("\n".join(lines) + "\n")
    s = step("s08_literal.py")
    lines = ["year,hits,literal"] + [f"{y},{s['hits'][y]},{n}" for y, n in s["counts"].items()]
    (OUT / "arxiv.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
