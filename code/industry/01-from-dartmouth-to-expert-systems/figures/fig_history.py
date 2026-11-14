"""Exact data for chapter 1's charts: the timeline with label positions spread so that no two
labels overlap, and the perceptron's mistakes per pass on AND and on XOR."""
import contextlib
import io
import re
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "industry" / HERE.name
KIND = {"promise": 0, "result": 1, "critique": 2, "funding": 3}


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def spread(years, gap=1.55):
    """Label positions: each at its year, pushed later until it is gap years below the last."""
    pos = []
    for y in years:
        pos.append(max(y, pos[-1] + gap) if pos else y)
    return pos


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = sorted(step("s01_timeline.py")["rows"], key=lambda r: (r["year"], KIND[r["kind"]]))
    lines, seen = ["x,year,pos,dy,kind,label"], {}
    for r, p in zip(rows, spread([r["year"] for r in rows]), strict=True):
        label = re.sub(r"\$(\d+)", r"\1 dollars", r["event"])  # no TeX specials in a chart's labels,
        label = label.replace(": ", " - ").replace("; ", " - ")  # and no separators pgfplots reads
        x = 0.03 - 0.014 * seen.get(r["year"], 0)  # two events of one year side by side
        seen[r["year"]] = seen.get(r["year"], 0) + 1
        lines.append(f"{x:.3f},{r['year']},{p:.2f},{p - r['year']:.2f},{KIND[r['kind']]},{r['year']} {label}")
    (OUT / "timeline.csv").write_text("\n".join(lines) + "\n")
    s = step("s03_xor.py")
    _, _, m_and = s["train"](s["X"], s["AND"], passes=20)
    _, _, m_xor = s["train"](s["X"], s["XOR"], passes=20)
    m_and += [0] * (20 - len(m_and))
    rows = ["pass,and,xor"] + [f"{i + 1},{a},{x}" for i, (a, x) in enumerate(zip(m_and, m_xor, strict=True))]
    (OUT / "perceptron.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
