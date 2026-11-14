"""Data for chapter 6's error chart, measured: the share of fields wrong on the test set by kind
of mess (s07's noises), for the first service (EXTRACTOR, checks, repair) and the shipped one
(C1 and C3); a refused document has every field wrong."""
import io
import json
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name
KINDS = ("none", "misread", "slash date up to day 12", "new family", "too long")


def main():
    sys.path.insert(0, str(HERE / "steps"))
    with redirect_stdout(io.StringIO()):
        s07 = runpy.run_path(str(HERE / "steps" / "s07_errors.py"), run_name="figure")
    test, texts, noises, fields = s07["test"], s07["texts"], s07["noises"], s07["FIELDS"]
    first = s07["Service"](s07["loaded"]()[0], name="first")
    served = {"first": [json.loads(r) for r in first.respond(texts, None)],
              "shipped": s07["records"]}
    rows = ["x,kind,documents,first,shipped"]
    for x, kind in enumerate(KINDS):
        keep = [i for i, (t, r, f) in enumerate(test) if kind in noises(t, r, f)]
        share = {name: sum(recs[i].get(f) != test[i][1][f] for i in keep for f in fields)
                 / (len(fields) * len(keep)) for name, recs in served.items()}
        rows.append(f"{x},{kind},{len(keep)},{share['first']:.3f},{share['shipped']:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "noise.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
