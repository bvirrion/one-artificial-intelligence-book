"""Data for chapter 6's per-field chart, measured: each field's accuracy with its 95 % interval, for
the regular expressions of s02 and the service of s05 (EXTRACTOR, checks and repair), on dev and
on the test documents of the two new families."""
import io
import json
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name


def main():
    sys.path.insert(0, str(HERE / "steps"))
    from docs import FIELDS, NEW_FAMILIES
    from lab.evalstats import mean_ci
    from patterns import regex_extract

    with redirect_stdout(io.StringIO()):
        s05 = runpy.run_path(str(HERE / "steps" / "s05_eval.py"), run_name="figure")
    service, dev, test = s05["service"], s05["dev"], s05["test"]
    keep = [d[2] in NEW_FAMILIES for d in test]  # served with all of test, as s05 serves it
    served = {"dev": [json.loads(r) for r in service.respond([t for t, _, _ in dev], None)],
              "new": [json.loads(r) for r, k in zip(service.respond([t for t, _, _ in test], None),
                                                    keep, strict=True) if k]}
    new = [d for d, k in zip(test, keep, strict=True) if k]
    series = {}
    for split, docs in (("dev", dev), ("new", new)):
        series[f"regex_{split}"] = [regex_extract(t) for t, _, _ in docs]
        series[f"model_{split}"] = served[split]
    rows = ["x,field," + ",".join(f"{s},{s}_low,{s}_high" for s in series)]
    for x, field in enumerate(FIELDS):
        cells = []
        for name, preds in series.items():
            docs = dev if name.endswith("dev") else new
            iv = mean_ci([float(p.get(field) == r[field]) for p, (_, r, _) in zip(preds, docs,
                                                                       strict=True)])
            cells += [f"{iv.estimate:.3f}", f"{max(iv.low, 0):.3f}", f"{min(iv.high, 1):.3f}"]
        rows.append(f"{x},{field}," + ",".join(cells))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fields.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
