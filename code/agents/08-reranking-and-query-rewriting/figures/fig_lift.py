"""Data for chapter 8's lift chart, measured: fused CROSS minus BM25 in MRR, with 95 % intervals
clustered by document, for each subject's test questions and for all 190 (s06)."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name


def main():
    sys.path.insert(0, str(HERE / "steps"))
    from lab.evalstats import paired_diff

    with redirect_stdout(io.StringIO()):
        s06 = runpy.run_path(str(HERE / "steps" / "s06_subjects.py"), run_name="figure")
    rr, docs = s06["rr"], s06["docs"]
    rows = ["y,name,lift,low,high"]
    groups = [(s, [k for k, d in enumerate(docs) if d.startswith(s + "/")])
              for s in sorted({d.split("/")[0] for d in docs})]
    for y, (name, js) in enumerate([("all", list(range(len(docs)))), *groups[::-1]], 1):
        iv = paired_diff(rr["fused"][js], rr["BM25"][js], clusters=[docs[k] for k in js]).interval
        rows.append(f"{y},{name} ({len(js)}),{iv.estimate:.3f},{iv.low:.3f},{iv.high:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lift.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
